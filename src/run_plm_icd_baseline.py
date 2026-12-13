"""PLM-ICD supervised baseline (Huang et al. 2022; Edin et al. 2023)
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["TORCH_COMPILE_DISABLE"] = "1"

import numpy as np
import pandas as pd

import evaluate_pipeline as ev
from paths import DATA_ROOT, SCRATCH_ROOT, USER_HOME

REPO = Path(__file__).resolve().parent.parent
COHORT = REPO / "data" / "processed" / "cohort_split.parquet"
CODES = REPO / "data" / "codes_top50.json"
DEFAULT_OUT_DIR = Path(DATA_ROOT + "/plm_icd_baseline")
# The exact commit of Edin's explainable-medical-coding that src/edin_attention.py is vendored
# from. Recorded in every run's config so a run is identifiable beyond the chunk_agg string
# (which has changed meaning: edin_cross_attention was an 8-head MultiheadAttention decoder before
# this rewrite, and is Edin's vendored LabelCrossAttention after it).
VENDORED_ATTENTION_COMMIT = "2c58d41bf7a4f1265f7bb000bfc75193c54caae2"
DEFAULT_ENCODER = SCRATCH_ROOT + "/RoBERTa-base-PM-M3-Voc-hf"
ENCODER_URL = "https://dl.fbaipublicfiles.com/biolm/RoBERTa-base-PM-M3-Voc-hf.tar.gz"
GRID = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 4)

NOTE_CANDIDATES = [
    DATA_ROOT + "/mimic_notes/discharge.csv.gz",
    USER_HOME + "/Desktop/MIMIC/mimic-iv-note-deidentified-free-text-clinical-notes-2/note/discharge.csv.gz",
]


def first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def get_repo_commit():
    """This repo's HEAD at launch, with a -dirty suffix if the working tree is modified."""
    import subprocess

    def _git(*a):
        return subprocess.check_output(["git", *a], cwd=str(REPO),
                                       stderr=subprocess.DEVNULL).decode().strip()
    try:
        h = _git("rev-parse", "HEAD")
        return h + ("-dirty" if _git("status", "--porcelain") else "")
    except Exception:
        return "unknown"


def load_notes(notes_path, hadm_ids):
    p = Path(notes_path)
    if p.is_dir():
        p = p / "discharge.csv.gz"
    notes = pd.read_csv(p, usecols=["hadm_id", "note_seq", "text"], low_memory=False)
    notes = notes[notes["hadm_id"].isin(hadm_ids)].sort_values(["hadm_id", "note_seq"])
    return notes.groupby("hadm_id")["text"].first().to_dict()


def build_plm_icd(encoder, num_labels, chunk_agg="mean_after"):
    import torch
    import torch.nn as nn

    from masked_attention import MaskedLabelAttention, MaskedLabelCrossAttention

    class PLMICD(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            d = encoder.config.hidden_size
            self.chunk_agg = chunk_agg
            if chunk_agg == "attn_before":
                # Edin's exact LAAT decoder (vendored LabelAttention), with our finite fp32
                # padding mask applied before the per-code token softmax.
                self.decoder = MaskedLabelAttention(
                    input_size=d, projection_size=d, num_classes=num_labels
                )
            elif chunk_agg == "edin_cross_attention":
                # Edin's exact label cross-attention decoder (vendored LabelCrossAttention),
                # scale=1.0, with our finite fp32 padding mask replacing the -inf mask.
                self.decoder = MaskedLabelCrossAttention(
                    input_size=d, num_classes=num_labels, scale=1.0
                )
            else:
                self.first = nn.Linear(d, num_labels)    # per-label attention scores
                self.second = nn.Linear(d, num_labels)   # per-label output vectors (weight C x d)

        def output_bias(self):
            # per-code output bias for --init-bias-prior. None when the decoder has no per-code
            # bias to seed: LabelCrossAttention's output_linear bias is a single shared scalar
            # (shape [1]), not [C], so prevalence seeding does not apply.
            if self.chunk_agg == "attn_before":
                return self.decoder.third_linear.bias        # [C]
            if self.chunk_agg == "edin_cross_attention":
                return None                                  # shared [1] bias, not per-code
            return self.second.bias

        def forward(self, input_ids, attention_mask, chunk):
            import torch
            B, Lpad = input_ids.shape
            nz = Lpad // chunk
            ids_chunks = input_ids.view(B * nz, chunk)
            # Guard fully-masked chunks BEFORE the encoder: a chunk that is entirely padding gives a
            # self-attention row that attends to nothing, which returns NaN (SDPA under bf16; eager
            # is set at load as a second line of defence). Force position 0 valid in any all-zero
            # chunk so the encoder emits finite reps. The DECODER still uses the ORIGINAL
            # attention_mask, which excludes every padded position (including this forced one), so
            # such chunks contribute nothing downstream either way.
            enc_mask = attention_mask.view(B * nz, chunk).clone()
            fully_masked = enc_mask.sum(dim=1) == 0                 # (B*nz,)
            if fully_masked.any():
                enc_mask[fully_masked, 0] = 1
            h = self.encoder(ids_chunks, attention_mask=enc_mask).last_hidden_state
            # Fail HERE, naming the batch index, rather than three layers down in sklearn.
            if not torch.isfinite(h).all():
                bad = (~torch.isfinite(h.view(B, nz, chunk, -1)).all(dim=(1, 2, 3))
                       ).nonzero(as_tuple=True)[0].tolist()
                raise FloatingPointError(
                    f"encoder produced non-finite hidden states for batch index/indices {bad} "
                    f"(chunk={chunk}, nz={nz}). This is the fully-masked-chunk / attention-NaN bug; "
                    f"check attn_implementation=eager and the fully-masked-chunk guard.")
            d = h.shape[-1]

            if self.chunk_agg in ("attn_before", "edin_cross_attention"):
                # Concatenate the per-chunk token reps into one (B, L, d) sequence and run Edin's
                # decoder over it. The unchunked (B, L) token mask reaches the decoder exactly as
                # in Edin's PLMICD.forward; the masked subclass neutralises padded tokens.
                H = h.view(B, Lpad, d)                                  # (B, L, d)
                return self.decoder(H, attention_masks=attention_mask)  # (B, C)

            # mean_after (fix): score each 128-token chunk independently, sigmoid per chunk,
            # THEN aggregate the per-chunk probabilities (mean over non-pad chunks). Returns the
            # doc logit whose sigmoid IS that aggregated prob, so BCEWithLogits/predict are unchanged.
            Hc = h.view(B, nz, chunk, d)                              # per-chunk token reps
            amc = attention_mask.view(B, nz, chunk)                   # per-chunk token mask
            att = self.first(Hc)                                      # (B, nz, chunk, C)
            att = att.masked_fill((amc == 0).unsqueeze(-1), -1e4)
            alpha = torch.softmax(att, dim=2)                         # over tokens WITHIN a chunk
            Mc = torch.einsum("bnkc,bnkd->bncd", alpha, Hc)          # (B, nz, C, d)
            chunk_logits = (Mc * self.second.weight).sum(-1) + self.second.bias   # (B, nz, C)
            p_chunk = torch.sigmoid(chunk_logits)                    # sigmoid FIRST
            valid = (amc.sum(-1) > 0).float().unsqueeze(-1)          # (B, nz, 1): chunk has real tokens
            p_doc = (p_chunk * valid).sum(1) / valid.sum(1).clamp(min=1.0)        # mean over valid chunks
            p_doc = p_doc.clamp(1e-6, 1 - 1e-6)
            return torch.log(p_doc) - torch.log1p(-p_doc)            # logit(p_doc); sigmoid() recovers p_doc

    return PLMICD()


def make_collate(pad_id, chunk, max_length):
    import torch

    def collate(batch):
        ids = [b["input_ids"] for b in batch]
        maxlen = min(max(len(x) for x in ids), max_length)
        L = ((maxlen + chunk - 1) // chunk) * chunk                # round up to a multiple of chunk
        inp = np.full((len(batch), L), pad_id, dtype=np.int64)
        am = np.zeros((len(batch), L), dtype=np.int64)
        for i, x in enumerate(ids):
            x = x[:L]
            inp[i, :len(x)] = x
            am[i, :len(x)] = 1
        labels = torch.tensor(np.stack([b["label"] for b in batch]), dtype=torch.float32)
        return torch.from_numpy(inp), torch.from_numpy(am), labels

    return collate


def make_scheduler(opt, warmup_frac, total_updates):
    # Edin's config: HF "linear" schedule -- linear warmup for warmup_frac of the OPTIMIZER
    # UPDATES, then linear decay to 0. Matches get_lr_scheduler(name="linear") in the source
    # (factories.py), which falls through to transformers.get_scheduler("linear").
    from transformers import get_scheduler
    warmup = int(warmup_frac * total_updates)
    return get_scheduler("linear", optimizer=opt,
                         num_warmup_steps=warmup, num_training_steps=total_updates)


def sample_wise_map(prob, true):
    """Edin's MeanAveragePrecision (eval/metrics.py): per-admission average precision over that
    admission's own code ranking, averaged over admissions that have >=1 positive. Admissions
    with 0 positive labels are EXCLUDED from this metric only (their AP is 0/0). Returns
    (map, n_excluded)."""
    order = np.argsort(-prob, axis=1)
    sorted_t = np.take_along_axis(true, order, axis=1).astype(np.float64)
    csum = np.cumsum(sorted_t, axis=1)
    denom = np.arange(1, true.shape[1] + 1)
    prec_at_k = csum / denom
    npos = sorted_t.sum(axis=1)
    has_pos = npos > 0
    ap = (prec_at_k * sorted_t).sum(axis=1)[has_pos] / npos[has_pos]
    return (float(ap.mean()) if ap.size else float("nan")), int((~has_pos).sum())


def predict(model, loader, device, chunk, amp):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for inp, am, _ in loader:
            inp, am = inp.to(device), am.to(device)
            with amp():
                logits = model(inp, am, chunk)
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)


def tune_thresholds(prob, true):
    from sklearn.metrics import f1_score
    thr = np.full(prob.shape[1], 0.5)
    for j in range(prob.shape[1]):
        if true[:, j].sum() == 0:
            continue
        best = -1.0
        for t in GRID:
            f = f1_score(true[:, j], (prob[:, j] >= t).astype(int), zero_division=0)
            if f > best:
                best, thr[j] = f, float(t)
    return thr


def per_code_block(true, prob, pred, code_list):
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    out = {}
    for j, c in enumerate(code_list):
        yj = true[:, j]
        auc = float(roc_auc_score(yj, prob[:, j])) if len(np.unique(yj)) > 1 else float("nan")
        out[c] = {"f1": float(f1_score(yj, pred[:, j], zero_division=0)),
                  "precision": float(precision_score(yj, pred[:, j], zero_division=0)),
                  "recall": float(recall_score(yj, pred[:, j], zero_division=0)),
                  "auc": auc, "n_pos": int(yj.sum())}
    return out


def long_preds(hadm, prob, true, code_list):
    return pd.concat([pd.DataFrame({"hadm_id": hadm, "code": c, "prob": prob[:, j],
                                    "label": true[:, j].astype(int)})
                      for j, c in enumerate(code_list)], ignore_index=True)


def run(args):
    import torch
    from contextlib import nullcontext
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # torch.device so a device string like "cuda:0" is handled: comparing the raw string to "cuda"
    # is False for "cuda:0", which silently ran fp32 while printing bf16 was on. Test .type.
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    amp = ((lambda: torch.autocast("cuda", dtype=torch.bfloat16))
           if device.type == "cuda" else nullcontext)

    repo_commit = get_repo_commit()

    # Model name follows the DECODER: attn_before is PLM-ICD (LAAT), edin_cross_attention is
    # PLM-CA (label cross-attention), mean_after is PLM-ICD (LAAT, per-chunk-mean aggregation).
    model_name = {"attn_before": "PLM-ICD", "edin_cross_attention": "PLM-CA",
                  "mean_after": "PLM-ICD"}[args.chunk_agg]
    md_slug = model_name.lower().replace("-", "_")           # PLM-CA -> plm_ca

    # Refuse to overwrite: each run gets its own --output-dir so the two decoder runs can't
    # collide on predictions / thresholds / metrics / the markdown summary. Create it up front so
    # the durable best-checkpoint can be written during training.
    out_dir = Path(args.output_dir)
    out_md = out_dir / f"{md_slug}_baseline.md"
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"ERROR: --output-dir {out_dir} is not empty. Refusing to overwrite. "
                 f"Pass a fresh --output-dir for this run.")
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_path = Path(args.encoder)
    if not enc_path.exists():
        sys.exit(f"ERROR: RoBERTa-PM encoder not found at {enc_path}.\n"
                 f"Download + unzip {ENCODER_URL} and pass --encoder <dir>.")

    notes_path = args.notes_path or (str(first_existing(NOTE_CANDIDATES)) or "")
    if not notes_path:
        sys.exit("ERROR: --notes-path (or MIMIC_NOTE_DIR) with discharge.csv.gz required")

    codes = [c["icd_code"] for c in json.load(open(args.codes))]
    n_labels = len(codes)
    cohort = pd.read_parquet(args.cohort)

    tok = AutoTokenizer.from_pretrained(str(enc_path))
    need = set()
    splits = {}
    for sp in ["train", "val", "test"]:
        frame = cohort[cohort["split"] == sp]
        hadm = [int(h) for h in frame["hadm_id"]]
        lim = {"train": args.limit_train, "val": args.limit_val, "test": args.limit_test}[sp]
        if lim:
            hadm = hadm[:lim]
        splits[sp] = hadm
        need.update(hadm)
    label_of = {int(h): np.array(v, dtype=np.int8) for h, v in zip(cohort["hadm_id"], cohort["label_vector"])}

    # Overfitting smoke test: restrict ALL splits to the same deliberately-chosen admissions
    # (train == val == test), so training loss going down is the only signal we're reading. The
    # hadm_ids come from src/select_smoke32.py and are identical across both decoder runs.
    if args.smoke_hadm_json:
        smoke = json.load(open(args.smoke_hadm_json))
        ids = [int(h) for h in smoke["hadm_ids"]]
        splits = {sp: list(ids) for sp in ["train", "val", "test"]}
        need = set(ids)
        print(f"  SMOKE TEST: train=val=test = {len(ids)} admissions from {args.smoke_hadm_json} "
              f"(covering {smoke.get('codes_covered', '?')}/{smoke.get('codes_total', '?')} of "
              f"{n_labels} codes with real positives)", file=sys.stderr)

    print(f"Loading notes for {len(need)} admissions + tokenizing (max_length={args.max_length}) ...",
          file=sys.stderr)
    note_text = load_notes(notes_path, need)

    def make_dataset(hadm):
        texts = [note_text.get(h, "") for h in hadm]
        ids = tok(texts, truncation=True, max_length=args.max_length)["input_ids"]
        return [{"input_ids": ids[i], "label": label_of[h]} for i, h in enumerate(hadm)]

    data = {sp: make_dataset(splits[sp]) for sp in splits}

    # Guard against a silent no-signal failure: if most inputs are just the tokenizer's special
    # tokens (no note text), every document looks identical to the encoder -> constant outputs
    # -> AUC ~0.5 even on high-prevalence codes. Print coverage and abort if a split is mostly empty.
    for sp in ["train", "val", "test"]:
        lens = np.array([len(r["input_ids"]) for r in data[sp]])
        frac_empty = float((lens <= 2).mean()) if len(lens) else 1.0   # <=2 == only <s>/</s>
        print(f"  {sp}: {len(lens)} docs, median tokens={int(np.median(lens)) if len(lens) else 0}, "
              f"empty={frac_empty:.1%}", file=sys.stderr)
        if frac_empty > 0.5:
            sys.exit(f"ERROR: {frac_empty:.0%} of {sp} admissions have empty note text (<=2 tokens). "
                     f"The model can't learn from empty inputs -> near-random predictions. Check "
                     f"--notes-path / discharge.csv.gz coverage for these hadm_ids.")

    # Physical batch per forward = min(batch_size, max_batch_size). If batch_size > max_batch_size,
    # gradient accumulation makes up the difference. ceil (not floor) so a non-divisible batch
    # accumulates AT LEAST batch_size examples rather than fewer.
    phys_batch = min(args.batch_size, args.max_batch_size)
    accumulate = max(1, math.ceil(args.batch_size / phys_batch))
    eff_examples = phys_batch * accumulate   # admissions accumulated per optimizer step
    collate = make_collate(tok.pad_token_id, args.chunk_size, args.max_length)
    # The train loader gets its own generator seeded from --seed so the shuffle is reproducible
    # independent of any other RNG consumption (model init, dropout).
    train_gen = torch.Generator()
    train_gen.manual_seed(args.seed)
    train_loader = DataLoader(data["train"], batch_size=phys_batch, shuffle=True,
                              collate_fn=collate, generator=train_gen)
    val_loader = DataLoader(data["val"], batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(data["test"], batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)

    Ytrain = np.array([label_of[h] for h in splits["train"]], dtype=np.int8)
    Yval = np.array([label_of[h] for h in splits["val"]], dtype=np.int8)
    Ytest = np.array([label_of[h] for h in splits["test"]], dtype=np.int8)
    n_val_zeropos = int((Yval.sum(axis=1) == 0).sum())
    print(f"  checkpoint metric = sample-wise mAP; excludes {n_val_zeropos}/{len(Yval)} val "
          f"admissions with 0 positive labels from the mAP only (not from training or test).",
          file=sys.stderr)

    print(f"Building PLM-ICD on {enc_path.name} (device={device}) ...", file=sys.stderr)
    # Fail fast if the RoBERTa-PM weights didn't actually load. AutoModel silently RE-INITIALISES
    # any weight whose checkpoint key doesn't match (easy to hit with a raw/mismatched conversion at
    # --encoder) -- a randomly-initialised encoder trains to near-random, the silent failure we saw.
    # missing_keys = model weights that were absent from the checkpoint (so freshly initialised).
    # attn_implementation="eager": SDPA returns NaN on a fully-masked chunk under bf16 autocast
    # (verified on the GPU cluster); eager does not. Matches the ModernBERT student (distill_to_modernbert.py).
    attn_impl = "eager"
    encoder, load_info = AutoModel.from_pretrained(str(enc_path), output_loading_info=True,
                                                   attn_implementation=attn_impl)
    randomly_init = [k for k in load_info.get("missing_keys", []) if not k.startswith("pooler")]
    if randomly_init:
        sys.exit(f"ERROR: {len(randomly_init)} encoder weights were randomly initialised, not loaded "
                 f"from {enc_path} (e.g. {randomly_init[:4]}). The checkpoint keys don't match "
                 f"AutoModel, so the encoder is random -> near-random predictions. Re-check the "
                 f"RoBERTa-PM conversion at --encoder.")
    print(f"  encoder loaded: {sum(p.numel() for p in encoder.parameters()):,} params, "
          f"0 randomly-initialised (excl. pooler)", file=sys.stderr)
    model = build_plm_icd(encoder, n_labels, chunk_agg=args.chunk_agg).to(device)

    # Decoder init consumed the global RNG; reseed so dropout / any in-training sampling is
    # reproducible from --seed regardless of how many draws model construction took.
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Encoder is fine-tuned WITH the decoder by DEFAULT. --freeze-encoder makes it a frozen
    # feature extractor (decoder-only training). Assert the default really is trainable.
    grad_checkpointing = False
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    else:
        n_enc_train = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
        assert n_enc_train > 0, ("expected a trainable encoder by default, but every encoder "
                                 "parameter has requires_grad=False")
        # Gradient checkpointing on the encoder, matching the ModernBERT student
        # (distill_to_modernbert.py): fine-tuning the encoder at up to 3,072 tokens has a similar
        # memory profile. Pointless when frozen (no encoder grads), so only when fine-tuning.
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        grad_checkpointing = True
        print(f"  encoder is TRAINABLE (default fine-tune): {n_enc_train:,} params; gradient "
              f"checkpointing ON (use_reentrant=False)", file=sys.stderr)

    # Seed the per-code output bias to logit(train prevalence) so the model starts near the base
    # rate instead of collapsing to all-negative. Skipped when the decoder has no per-code bias.
    if args.init_bias_prior:
        out_bias = model.output_bias()
        if out_bias is None or out_bias.numel() != n_labels:
            print("  init_bias_prior SKIPPED: this decoder has no per-code output bias "
                  "(LabelCrossAttention uses a single shared scalar bias).", file=sys.stderr)
        else:
            prev = np.clip(Ytrain.mean(axis=0), 1e-4, 1 - 1e-4)
            bias0 = np.log(prev) - np.log1p(-prev)
            with torch.no_grad():
                out_bias.copy_(torch.tensor(bias0, dtype=out_bias.dtype))
            print(f"  init bias to logit(prevalence): range [{bias0.min():.2f}, {bias0.max():.2f}]",
                  file=sys.stderr)

    # Separate decoder / encoder learning rates (both fall back to --lr)
    lr_head = args.lr_head if args.lr_head is not None else args.lr
    lr_enc = args.lr_encoder if args.lr_encoder is not None else args.lr
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    groups = [{"params": head_params, "lr": lr_head}]
    enc_trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    if enc_trainable:
        groups.append({"params": enc_trainable, "lr": lr_enc})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    n_train_params = sum(p.numel() for g in groups for p in g["params"])
    print(f"  trainable: {n_train_params:,} params (encoder {'trainable' if enc_trainable else 'FROZEN'}), "
          f"lr_head={lr_head} lr_enc={lr_enc if enc_trainable else 'n/a'}", file=sys.stderr)

    # Scheduler steps once per OPTIMIZER UPDATE (not per batch); warmup is a fraction of updates.
    updates_per_epoch = math.ceil(len(train_loader) / accumulate)
    total_updates = updates_per_epoch * args.epochs
    scheduler = make_scheduler(opt, args.warmup_frac, total_updates)
    crit = torch.nn.BCEWithLogitsLoss()
    print(f"  batch: physical {phys_batch} x accumulate {accumulate} = effective {phys_batch*accumulate}; "
          f"{updates_per_epoch} updates/epoch, {total_updates} total, warmup {int(args.warmup_frac*total_updates)}, "
          f"linear decay; bf16 autocast, no GradScaler.", file=sys.stderr)

    best_map, best_state, best_epoch = -1.0, None, -1
    no_improve, grad_checked = 0, False
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        if args.freeze_encoder:
            model.encoder.eval()   # frozen extractor -> no dropout / BN drift
        opt.zero_grad()
        for step, (inp, am, labels) in enumerate(train_loader):
            inp, am, labels = inp.to(device), am.to(device), labels.to(device)
            with amp():
                logits = model(inp, am, args.chunk_size)
                # Divide by the accumulated EXAMPLE count, not the microbatch count: weight this
                # microbatch's mean loss by its own admission count (labels.size(0)) over the
                # per-step total (eff_examples). Summed across the window this is the mean over
                # ALL accumulated examples -- equivalent to one big batch. Plain `/accumulate`
                # would be a mean of per-microbatch means, mis-weighting a short final microbatch.
                loss = crit(logits.float(), labels) * (labels.size(0) / eff_examples)
            loss.backward()
            # Assert the model actually learns: finite, nonzero gradients after the 1st backward.
            # Decoder is always trainable; encoder only when fine-tuning.
            if not grad_checked:
                def _grad_sum(params, who):
                    grads = [p.grad for p in params if p.grad is not None]
                    assert grads, f"{who} received NO gradients after the first backward"
                    s = sum(float(g.detach().abs().sum()) for g in grads)
                    assert np.isfinite(s) and s > 0, (
                        f"{who} gradients are not finite/nonzero after the first backward: sum|grad|={s}")
                    return len(grads), s
                dec_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
                nd, dsum = _grad_sum(dec_params, "decoder")
                print(f"  decoder grad check OK: {nd} grad tensors, sum|grad|={dsum:.3e}", file=sys.stderr)
                if not args.freeze_encoder:
                    ne, esum = _grad_sum(list(model.encoder.parameters()), "encoder")
                    print(f"  encoder grad check OK: {ne} grad tensors, sum|grad|={esum:.3e}",
                          file=sys.stderr)
                grad_checked = True
            if ((step + 1) % accumulate == 0) or (step + 1 == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad()
            if step % 200 == 0:
                # report the plain per-example mean loss (undo the accumulation weighting)
                disp = loss.item() * eff_examples / labels.size(0)
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss={disp:.3f}",
                      file=sys.stderr)
        vp = predict(model, val_loader, device, args.chunk_size, amp)
        vmap, _ = sample_wise_map(vp, Yval)
        print(f"[epoch {epoch}] val sample-wise mAP={vmap:.4f}  ({(time.time()-t0)/60:.1f}min)",
              file=sys.stderr)
        if vmap > best_map:
            best_map, best_epoch, no_improve = vmap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # Durable best checkpoint, written atomically (temp -> os.replace) so a crash mid-write
            # can't corrupt it. Includes everything needed to resume or reload.
            ckpt = {"epoch": epoch, "best_val_sample_wise_map": best_map,
                    "model_state": best_state, "optimizer_state": opt.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "args": vars(args)}
            tmp_ckpt = out_dir / "best_model.pt.tmp"
            torch.save(ckpt, tmp_ckpt)
            os.replace(tmp_ckpt, out_dir / "best_model.pt")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[early stop] no val sample-wise mAP improvement for {args.patience} epochs "
                      f"(best={best_map:.4f} @epoch {best_epoch})", file=sys.stderr)
                break

    model.load_state_dict(best_state)

    prob_val = predict(model, val_loader, device, args.chunk_size, amp)
    prob_test = predict(model, test_loader, device, args.chunk_size, amp)
    # Fail with a clear message if any probability is non-finite, rather than letting a NaN reach
    # roc_auc_score / threshold tuning as an opaque traceback.
    for nm, arr in [("val", prob_val), ("test", prob_test)]:
        if not np.isfinite(arr).all():
            n_bad = int((~np.isfinite(arr)).sum())
            sys.exit(f"ERROR: {n_bad} non-finite (NaN/Inf) values in {nm} probabilities before "
                     f"evaluation. Aborting rather than passing them to roc_auc_score. Likely a "
                     f"fully-masked-chunk / attention NaN upstream (attn_implementation=eager?).")
    thr = tune_thresholds(prob_val, Yval)
    thr_map = {codes[j]: float(thr[j]) for j in range(n_labels)}

    long_preds(splits["val"], prob_val, Yval, codes).to_parquet(out_dir / "predictions_val.parquet", index=False)
    long_preds(splits["test"], prob_test, Ytest, codes).to_parquet(out_dir / "predictions_test.parquet", index=False)
    (out_dir / "tuned_thresholds.json").write_text(json.dumps(thr_map, indent=2))

    pred_val_05 = (prob_val >= 0.5).astype(int)
    pred_val_t = (prob_val >= thr).astype(int)
    pred_test_t = (prob_test >= thr).astype(int)
    m_val = {"aggregate": ev.compute_block(Yval, pred_val_05, prob_val),
             "per_code": per_code_block(Yval, prob_val, pred_val_05, codes), "best_epoch": best_epoch}
    m_val_t = {"aggregate": ev.compute_block(Yval, pred_val_t, prob_val),
               "per_code": per_code_block(Yval, prob_val, pred_val_t, codes)}
    m_test_t = {"aggregate": ev.compute_block(Ytest, pred_test_t, prob_test),
                "per_code": per_code_block(Ytest, prob_test, pred_test_t, codes)}
    approach = ("decoder-only (encoder frozen)" if args.freeze_encoder
                else "encoder + decoder fine-tuned together")
    # Identify the run beyond the chunk_agg string: the decoder CLASS actually instantiated, the
    # exact vendored-attention commit, and this repo's HEAD at launch.
    decoder_class = type(model.decoder).__name__ if hasattr(model, "decoder") else "MeanAfterPerChunk"
    meta = {"model": model_name, "encoder": str(enc_path), "approach": approach,
            "checkpoint_metric": "sample_wise_map", "best_val_sample_wise_map": best_map,
            "n_train": len(splits["train"]), "n_val": len(splits["val"]), "n_test": len(splits["test"]),
            "config": {"lr": args.lr, "batch_size": args.batch_size,
                       "max_batch_size": args.max_batch_size, "physical_batch_size": phys_batch,
                       "accumulate_grad_batches": accumulate, "eff_examples_per_step": eff_examples,
                       "epochs": args.epochs,
                       "max_length": args.max_length, "chunk_size": args.chunk_size,
                       "weight_decay": args.weight_decay, "freeze_encoder": args.freeze_encoder,
                       "lr_head": args.lr_head, "lr_encoder": args.lr_encoder,
                       "warmup_frac": args.warmup_frac, "scheduler": "linear",
                       "patience": args.patience, "checkpoint_metric": "sample_wise_map",
                       "init_bias_prior": args.init_bias_prior, "chunk_agg": args.chunk_agg,
                       "decoder_class": decoder_class,
                       "attn_implementation": attn_impl,
                       "gradient_checkpointing": grad_checkpointing,
                       "torch_compile_disable": os.environ.get("TORCH_COMPILE_DISABLE"),
                       "vendored_attention_commit": VENDORED_ATTENTION_COMMIT,
                       "repo_commit": repo_commit}}
    (out_dir / "metrics_val.json").write_text(json.dumps(ev.clean_nan({**meta, **m_val}), indent=2))
    (out_dir / "metrics_val_tuned.json").write_text(json.dumps(ev.clean_nan({**meta, **m_val_t}), indent=2))
    (out_dir / "metrics_test_tuned.json").write_text(json.dumps(ev.clean_nan({**meta, **m_test_t}), indent=2))
    out_md.write_text(build_md(meta, m_val["aggregate"], m_val_t["aggregate"], m_test_t["aggregate"]))

    a = m_test_t["aggregate"]
    frozen = "encoder FROZEN (decoder-only)" if args.freeze_encoder else "encoder+decoder fine-tuned"
    print("=" * 64)
    print(f"{model_name} baseline ({frozen}, chunk_agg={args.chunk_agg}, best_epoch={best_epoch}, "
          f"best val sample-wise mAP={best_map:.4f})")
    print(f"  TEST (val-tuned thresholds): micro_f1={ev.fmt(a['micro_f1'])}  "
          f"macro_f1={ev.fmt(a['macro_f1'])}  mean_auc={ev.fmt(a['mean_auc'])}  "
          f"P@5={ev.fmt(a['p_at_5'])}  P@8={ev.fmt(a['p_at_8'])}")
    print(f"  outputs -> {out_dir}\n           {out_md}")
    return meta


def build_md(meta, val05, valt, testt):
    cols = [("micro_f1", "micro-F1"), ("macro_f1", "macro-F1"), ("mean_auc", "mean AUC"),
            ("p_at_5", "P@5"), ("p_at_8", "P@8")]
    c = meta["config"]
    L = [f"# {meta['model']} baseline\n",
         f"{meta['model']} baseline (Huang et al. 2022; Edin et al. 2023/2024 setup), **{meta['approach']}** "
         f"on our train split ({meta['n_train']:,}) for our 50-code space, evaluated on our val "
         f"({meta['n_val']:,}) and test ({meta['n_test']:,}).\n",
         "> **Why train on our split, not the released checkpoint:** Edin et al.'s 7,942-code label set "
         "is a superset of our 50, but their patient-level split differs from ours over the same ~122k "
         "MIMIC-IV admissions — so their pretrained model trained on ~73% of our eval patients. "
         "Using it on our splits would be train-test leakage. Training on our train split is the "
         "leakage-free, apples-to-apples baseline.\n",
         f"_Config (Edin config @2c58d41, decoder={c['chunk_agg']}): RoBERTa-PM encoder, AdamW, lr "
         f"{c['lr']}, weight_decay {c['weight_decay']}, batch {c['batch_size']} (physical "
         f"{c['physical_batch_size']} × accumulate {c['accumulate_grad_batches']}), {c['epochs']} epochs, "
         f"chunk {c['chunk_size']}, max_length {c['max_length']}, warmup {c['warmup_frac']} + linear "
         f"decay, checkpoint + early stop (patience {c['patience']}) on validation sample-wise mAP._\n",
         "| Setting | " + " | ".join(h for _, h in cols) + " |",
         "|---|" + "---:|" * len(cols)]
    for name, blk in [("Val @0.5", val05), ("Val (tuned thresholds)", valt),
                      ("**Test (val-tuned thresholds)**", testt)]:
        L.append(f"| {name} | " + " | ".join(ev.fmt(blk[k]) for k, _ in cols) + " |")
    L.append("\n_Test row with val-tuned thresholds is the headline number to compare against the "
             "teacher, probes, and ModernBERT student._\n")
    return "\n".join(L)


def build_parser():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes-path", default=os.environ.get("MIMIC_NOTE_DIR", ""))
    ap.add_argument("--encoder", default=DEFAULT_ENCODER, help="RoBERTa-base-PM-M3-Voc-hf dir")
    ap.add_argument("--cohort", default=str(COHORT))
    ap.add_argument("--codes", default=str(CODES))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR),
                    help="output dir for predictions/metrics/markdown; refuses to start if non-empty")
    ap.add_argument("--lr", type=float, default=5e-5, help="fallback LR for groups without a specific one")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="freeze the RoBERTa encoder (default: fine-tune encoder + decoder together)")
    ap.add_argument("--lr-encoder", type=float, default=None, help="encoder LR (default: --lr)")
    ap.add_argument("--lr-head", type=float, default=None, help="decoder LR (default: --lr)")
    ap.add_argument("--warmup-frac", type=float, default=0.1,
                    help="fraction of optimizer updates for linear warmup, then linear decay to 0 "
                         "(Edin config: 0.1)")
    ap.add_argument("--init-bias-prior", action="store_true",
                    help="init the per-code output bias to logit(train prevalence); no-op for the "
                         "cross-attention decoder (shared scalar bias)")
    ap.add_argument("--chunk-agg", required=True,
                    choices=["mean_after", "attn_before", "edin_cross_attention"],
                    help="REQUIRED (no default, so a forgotten flag can't silently launch a long run): "
                         "mean_after per-chunk sigmoid then mean; attn_before Edin's vendored "
                         "LabelAttention (LAAT); edin_cross_attention Edin's vendored LabelCrossAttention")
    ap.add_argument("--batch-size", type=int, default=16, help="effective batch (accumulate if > max-batch-size)")
    ap.add_argument("--max-batch-size", type=int, default=16,
                    help="max physical batch per forward; if < --batch-size, gradient accumulation "
                         "makes up the difference (use to drop the physical batch if it won't fit)")
    ap.add_argument("--patience", type=int, default=3,
                    help="early-stopping patience on validation sample-wise mAP (Edin config: 3)")
    ap.add_argument("--smoke-hadm-json", default="",
                    help="overfitting smoke test: restrict ALL splits to these hadm_ids (train=val=test); "
                         "produced by src/select_smoke32.py")
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-length", type=int, default=3072)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--device", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--limit-test", type=int, default=0)
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

"""Probe-KD Stage 3: distill the 50 per-code probes into ModernBERT.
"""

import argparse
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import numpy as np
import pandas as pd
from paths import DATA_ROOT, SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

DEFAULT_STUDENT = "answerdotai/ModernBERT-base"
DEFAULT_NOTES = DATA_ROOT + "/mimic_notes/discharge.csv.gz"
DEFAULT_PROBES_DIR = SCRATCH_ROOT + "/probes"
DEFAULT_OUT = SCRATCH_ROOT + "/student"
DEFAULT_TEACHER = "qwen2.5-32b"
MAX_NOTE_TOKENS = 3000


def load_notes(notes_path, hadm_ids):
    p = Path(notes_path)
    if p.is_dir():
        p = p / "discharge.csv.gz"
    notes = pd.read_csv(p, usecols=["hadm_id", "note_seq", "text"], low_memory=False)
    notes = notes[notes["hadm_id"].isin(hadm_ids)].sort_values(["hadm_id", "note_seq"])
    return notes.groupby("hadm_id")["text"].first().to_dict()


def load_probe_probs(path, code_list, value="prob"):
    """hadm_id -> (50,) soft labels from column `value`, in codes order (NaN if absent)."""
    pt = pd.read_parquet(path)
    piv = pt.pivot_table(index="hadm_id", columns="code", values=value).reindex(columns=code_list)
    arr = piv.to_numpy(dtype=np.float32)
    return {int(h): arr[i] for i, h in enumerate(piv.index.to_numpy())}


def build_split(split, cohort, note_text, code_list, tokenizer, max_len, limit, probe_probs=None, probe_labels=None):
    frame = cohort[cohort["split"] == split]
    hadm_ids = [int(h) for h in frame["hadm_id"]]
    if limit:
        hadm_ids = hadm_ids[:limit]
    label_of = {int(h): v for h, v in zip(frame["hadm_id"], frame["label_vector"])}

    # Tokenize once (truncate to the same 3000-token budget the teacher saw); pad per-batch later
    texts = [note_text.get(h, "") for h in hadm_ids]
    n_missing = sum(1 for t in texts if not t.strip())
    if n_missing:
        print(f"[{split}] WARNING: {n_missing} admissions have no note text", file=sys.stderr)
    input_ids = tokenizer(texts, truncation=True, max_length=max_len)["input_ids"]

    Y = np.array([label_of[h] for h in hadm_ids], dtype=np.float32)

    # Override Y with fair binary from probe_labels when provided (fair student BCE target)
    if probe_labels is not None:
        n_over_row, n_over_cell = 0, 0
        for i, h in enumerate(hadm_ids):
            v = probe_labels.get(h)
            if v is None:
                n_over_row += 1
                continue
            mask = np.isnan(v)
            vv = v.copy()
            vv[mask] = Y[i][mask]  # fall back to true label for missing cells
            Y[i] = vv
            n_over_cell += int(mask.sum())
        if n_over_row or n_over_cell:
            print(f"[{split}] BCE-col override: {n_over_row} missing admissions kept true labels, "
                  f"{n_over_cell} missing cells filled from true labels", file=sys.stderr)

    P = None
    if probe_probs is not None:
        # Missing probe entries (absent hadm, or codes the probe run didn't cover) fall back
        # to the hard label -- the KL term then just reinforces ground truth for those cells.
        P = np.zeros((len(hadm_ids), len(code_list)), dtype=np.float32)
        n_row, n_cell = 0, 0
        for i, h in enumerate(hadm_ids):
            v = probe_probs.get(h)
            if v is None:
                P[i] = Y[i]
                n_row += 1
            else:
                mask = np.isnan(v)
                vv = v.copy()
                vv[mask] = Y[i][mask]
                P[i] = vv
                n_cell += int(mask.sum())
        if n_row or n_cell:
            print(f"[{split}] filled probe labels from y_true: {n_row} missing admissions, "
                  f"{n_cell} missing cells", file=sys.stderr)

    data = []
    for i, h in enumerate(hadm_ids):
        item = {"input_ids": input_ids[i], "label": Y[i]}
        if P is not None:
            item["probe"] = P[i]
        data.append(item)
    return hadm_ids, data, Y


def make_collate(tokenizer):
    import torch

    def collate(batch):
        enc = tokenizer.pad({"input_ids": [b["input_ids"] for b in batch]}, return_tensors="pt")
        labels = torch.tensor(np.stack([b["label"] for b in batch]), dtype=torch.float32)
        probe = None
        if "probe" in batch[0]:
            probe = torch.tensor(np.stack([b["probe"] for b in batch]), dtype=torch.float32)
        return enc, labels, probe

    return collate


def distill_loss(logits, y_true, p_probe, alpha, temperature):
    import torch
    import torch.nn.functional as F

    # Hard-label term on raw logits, summed over codes, mean over batch
    bce = F.binary_cross_entropy_with_logits(logits, y_true, reduction="none").sum(1).mean()
    # Soft-label term: recover probe logits, temperature-scale both sides, soft-target BCE
    p = p_probe.clamp(1e-6, 1 - 1e-6)
    probe_logit = torch.log(p) - torch.log1p(-p)
    soft_target = torch.sigmoid(probe_logit / temperature)
    kl = F.binary_cross_entropy_with_logits(logits / temperature, soft_target,
                                            reduction="none").sum(1).mean()
    return alpha * kl + (1 - alpha) * bce


def predict_probs(model, loader, device, amp_ctx):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for enc, _, _ in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            with amp_ctx():
                logits = model(**enc).logits
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)


def split_metrics(Y, probs, code_list, threshold):
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    preds = (probs >= threshold).astype(int)
    per = {}
    for j, c in enumerate(code_list):
        yj = Y[:, j].astype(int)
        auc = float(roc_auc_score(yj, probs[:, j])) if len(np.unique(yj)) > 1 else float("nan")
        per[c] = {
            "f1": float(f1_score(yj, preds[:, j], zero_division=0)),
            "precision": float(precision_score(yj, preds[:, j], zero_division=0)),
            "recall": float(recall_score(yj, preds[:, j], zero_division=0)),
            "auc": auc,
            "n_pos": int(yj.sum()),
        }
    aucs = [v["auc"] for v in per.values() if np.isfinite(v["auc"])]
    agg = {
        "micro_f1": float(f1_score(Y.astype(int), preds, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(Y.astype(int), preds, average="macro", zero_division=0)),
        "mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "median_auc": float(np.median(aucs)) if aucs else float("nan"),
    }
    return per, agg


def long_preds(hadm_ids, probs, Y, code_list):
    frames = [pd.DataFrame({"hadm_id": hadm_ids, "code": c, "prob": probs[:, j],
                            "label": Y[:, j].astype(int)})
              for j, c in enumerate(code_list)]
    return pd.concat(frames, ignore_index=True)


def run(args):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device == "cuda"

    def amp_ctx():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()

    codes = json.load(open(args.codes))
    code_list = [c["icd_code"] for c in codes]
    n_codes = len(code_list)

    # Soft-label source: an explicit --train-predictions (e.g. fairness-adjusted probe preds)
    # overrides the default Stage-2 location. --soft-col picks the column (prob or pred).
    probe_path = Path(args.train_predictions) if args.train_predictions \
        else Path(args.probes_dir) / args.teacher_id / "predictions_train.parquet"
    if not probe_path.exists():
        sys.exit(f"ERROR: soft labels not found at {probe_path} -- run the producing stage first")

    cohort = pd.read_parquet(args.cohort)
    tokenizer = AutoTokenizer.from_pretrained(args.student)

    # Which admissions we need notes for (train limited + val + test)
    need = set()
    for split, lim in [("train", args.limit_train), ("val", args.limit_val), ("test", args.limit_test)]:
        ids = [int(h) for h in cohort[cohort["split"] == split]["hadm_id"]]
        need.update(ids[:lim] if lim else ids)
    print(f"Loading notes for {len(need)} admissions ...", file=sys.stderr)
    note_text = load_notes(args.notes_path, need)

    print(f"Loading soft labels ({probe_path.name}, col={args.soft_col}) + tokenizing ...", file=sys.stderr)
    probe_probs = load_probe_probs(probe_path, code_list, args.soft_col)
    probe_labels = load_probe_probs(probe_path, code_list, args.bce_col) if args.bce_col else None
    if probe_labels is not None:
        print(f"[BCE-col] loaded {args.bce_col!r} as BCE target from {probe_path.name}", file=sys.stderr)
    hadm_tr, data_tr, Ytr = build_split("train", cohort, note_text, code_list, tokenizer,
                                        args.max_length, args.limit_train, probe_probs, probe_labels)
    hadm_val, data_val, Yval = build_split("val", cohort, note_text, code_list, tokenizer,
                                           args.max_length, args.limit_val, probe_probs=None, probe_labels=probe_labels)
    hadm_test, data_test, Ytest = build_split("test", cohort, note_text, code_list, tokenizer,
                                              args.max_length, args.limit_test, probe_probs=None, probe_labels=probe_labels)

    collate = make_collate(tokenizer)
    train_loader = DataLoader(data_tr, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(data_val, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(data_test, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)

    print(f"Loading student {args.student} (device={device}) ...", file=sys.stderr)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.student, num_labels=n_codes, problem_type="multi_label_classification", attn_implementation="eager").to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # teacher_id namespaces outputs (and located the probe labels above). An optional
    # --out-subdir adds a leaf under it, e.g. a hyperparameter tag for a grid sweep.
    out_dir = Path(args.out_dir) / args.teacher_id
    if args.out_subdir:
        out_dir = out_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    best_micro, best_epoch, best_state = -1.0, -1, None
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for step, (enc, labels, probe) in enumerate(train_loader):
            enc = {k: v.to(device) for k, v in enc.items()}
            labels, probe = labels.to(device), probe.to(device)
            opt.zero_grad()
            with amp_ctx():
                logits = model(**enc).logits
                loss = distill_loss(logits.float(), labels, probe, args.alpha, args.temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={loss.item():.3f}", file=sys.stderr)

        val_probs = predict_probs(model, val_loader, device, amp_ctx)
        _, val_agg = split_metrics(Yval, val_probs, code_list, args.threshold)
        print(f"[epoch {epoch}] train_loss={running/max(len(train_loader),1):.3f}  "
              f"val_micro_f1={val_agg['micro_f1']:.4f}  val_macro_f1={val_agg['macro_f1']:.4f}  "
              f"({(time.time()-t0)/60:.1f}min)", file=sys.stderr)
        if val_agg["micro_f1"] > best_micro:
            best_micro, best_epoch = val_agg["micro_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # Durable best checkpoint, written atomically (temp -> os.replace) so a crash mid-write
            # can't corrupt it. Same pattern as run_plm_icd_baseline.py.
            tmp_ckpt = out_dir / "best_model.pt.tmp"
            torch.save({"epoch": epoch, "best_val_micro_f1": best_micro,
                        "model_state": best_state, "optimizer_state": opt.state_dict(),
                        "args": vars(args)}, tmp_ckpt)
            os.replace(tmp_ckpt, out_dir / "best_model.pt")

    model.load_state_dict(best_state)  # roll back to best-val-micro-F1 epoch
    torch.save({
        "state_dict": model.state_dict(),
        "student_id": args.student,
        "teacher_id": args.teacher_id,
        "code_list": code_list,
        "num_labels": n_codes,
        "best_epoch": best_epoch,
        "best_val_micro_f1": best_micro,
        "config": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                   "alpha": args.alpha, "temperature": args.temperature,
                   "max_length": args.max_length, "weight_decay": args.weight_decay},
    }, out_dir / "modernbert_best.pt")

    # Final predictions + metrics from the best checkpoint
    val_probs = predict_probs(model, val_loader, device, amp_ctx)
    test_probs = predict_probs(model, test_loader, device, amp_ctx)
    val_per, val_agg = split_metrics(Yval, val_probs, code_list, args.threshold)
    test_per, test_agg = split_metrics(Ytest, test_probs, code_list, args.threshold)

    long_preds(hadm_val, val_probs, Yval, code_list).to_parquet(out_dir / "predictions_val.parquet", index=False)
    long_preds(hadm_test, test_probs, Ytest, code_list).to_parquet(out_dir / "predictions_test.parquet", index=False)

    metrics = {
        "teacher_id": args.teacher_id,
        "student_id": args.student,
        "n_codes": n_codes,
        "n_train": len(hadm_tr), "n_val": len(hadm_val), "n_test": len(hadm_test),
        "best_epoch": best_epoch,
        "config": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                   "alpha": args.alpha, "temperature": args.temperature,
                   "max_length": args.max_length, "weight_decay": args.weight_decay,
                   "threshold": args.threshold},
        "val": {"aggregate": val_agg, "per_code": val_per},
        "test": {"aggregate": test_agg, "per_code": test_per},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("=" * 64)
    print(f"Distillation done: teacher_id={args.teacher_id}  best_epoch={best_epoch}")
    print(f"  val  micro_f1={val_agg['micro_f1']:.4f}  macro_f1={val_agg['macro_f1']:.4f}  "
          f"mean_auc={val_agg['mean_auc']:.4f}")
    print(f"  test micro_f1={test_agg['micro_f1']:.4f}  macro_f1={test_agg['macro_f1']:.4f}  "
          f"mean_auc={test_agg['mean_auc']:.4f}")
    print(f"  outputs -> {out_dir}")
    return metrics, out_dir


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=DEFAULT_STUDENT)
    ap.add_argument("--notes-path", default=DEFAULT_NOTES, help="discharge.csv.gz (file or its dir)")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--probes-dir", default=DEFAULT_PROBES_DIR, help="Stage-2 output root")
    ap.add_argument("--train-predictions", default="",
                    help="explicit soft-label parquet (overrides probes-dir/teacher-id/predictions_train.parquet)")
    ap.add_argument("--soft-col", default="prob", help="soft-label column to read (prob, or pred for fair probes)")
    ap.add_argument("--bce-col", default="", help="if set (e.g. 'pred'), override BCE target with this column from --train-predictions instead of cohort true labels")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--out-subdir", default="",
                    help="optional leaf dir under <out-dir>/<teacher-id> (e.g. a grid tag alpha_X_T_Y)")
    ap.add_argument("--teacher-id", default=DEFAULT_TEACHER,
                    help="namespaces outputs + locates the probe soft labels")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--alpha", type=float, default=0.7, help="weight on the KL/distillation term")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--max-length", type=int, default=MAX_NOTE_TOKENS)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit-train", type=int, default=0, help="cap train admissions (debug; 0=all)")
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--limit-test", type=int, default=0)
    ap.add_argument("--device", default="", help="cuda / cpu (default: auto)")
    ap.add_argument("--seed", type=int, default=42)
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

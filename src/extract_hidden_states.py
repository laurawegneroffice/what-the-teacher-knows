"""Extract teacher hidden states.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from paths import SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = "Qwen/Qwen2.5-32B-Instruct"
DEFAULT_OUT = SCRATCH_ROOT + "/hidden_states"
N_LAYERS = 16          # last 16 decoder layers
MAX_NOTE_TOKENS = 3000  # same truncation as the teacher pilot

SYSTEM_PROMPT = (
    "You are a highly skilled medical coding assistant analyzing hospital discharge "
    "summaries to identify diagnoses."
)


def build_prompt(tokenizer, note_text):
    # Note first, then the diagnostic question -- primes the model to summarize the
    # note's diagnoses, so the last-token state is a diagnosis-relevant pooled vector.
    user = (
        "====== Discharge Summary ======\n"
        f"{note_text}\n"
        "====== Question ======\n"
        "What are the relevant ICD-10 diagnoses for this admission?"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    # add_generation_prompt=True -> prompt ends at the assistant generation anchor, the
    # chat-model stand-in for an "Answer:" last-token position.
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def truncate_note(tokenizer, text):
    ids = tokenizer(text, add_special_tokens=False, truncation=True,
                    max_length=MAX_NOTE_TOKENS)["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True)


def load_model(model_id, dtype):
    import torch
    from transformers import AutoModelForCausalLM

    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    # Grabbing just the transformer backbone (.model) and dropping lm_head -- we only
    # need residual-stream hidden states from the decoder layers, never logits. The full
    # CausalLM forward computes logits over the whole vocab (batch x seq x 152k, ~27 GB
    # in fp32), which OOMs at batch 16. The backbone never allocates that. Hidden-state
    # values are unchanged: the decoder layers compute the same thing either way.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True
    ).model
    model.eval()
    return model


def register_hooks(model):
    """Hook the last N_LAYERS decoder blocks; each grabs its output at the last token.

    Returns (target_layer_indices, captured_dict, handles, state). `state['last_idx']`
    is set per batch to the last real-token index of each sequence; the hooks read it.
    We capture only the last-token slice (B, hidden) per layer, so we never retain full
    (B, seq, hidden) hidden states -- that's the whole reason for hooks over
    output_hidden_states=True (which would materialize all 65 layers full-length on GPU).
    """
    import torch

    # Backbone exposes .layers directly; a full CausalLM would be .model.layers -- handle both.
    layers = model.layers if hasattr(model, "layers") else model.model.layers
    total = len(layers)
    target = list(range(total - N_LAYERS, total))
    captured = {}
    handles = []
    state = {"last_idx": None}

    def make_hook(pos):
        def hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            dev = hs.device
            idx = state["last_idx"].to(dev)
            ar = torch.arange(hs.shape[0], device=dev)
            captured[pos] = hs[ar, idx].to("cpu", torch.float16)
        return hook

    for p in target:
        handles.append(layers[p].register_forward_hook(make_hook(p)))
    return target, captured, handles, state


def extract_batch(model, tokenizer, prompts, target, captured, state, input_device):
    import torch

    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
    enc = {k: v.to(input_device) for k, v in enc.items()}
    # Right padding + gather at the last real token: padded tokens sit after the real
    # ones and the causal mask blocks them, so each sequence's last-token state is
    # identical to what it'd be unpadded. last_idx picks that token per row.
    state["last_idx"] = enc["attention_mask"].sum(1) - 1
    captured.clear()
    with torch.no_grad():
        model(**enc, use_cache=False)
    mat = torch.stack([captured[p] for p in target], dim=1)  # (B, N_LAYERS, hidden)
    return mat.numpy()


# ---- HDF5 incremental store (resumable) -----------------------------------

def open_store(path, hidden_dim):
    f = h5py.File(path, "a")
    if "hadm_id" not in f:
        f.create_dataset("hadm_id", shape=(0,), maxshape=(None,), dtype="int64",
                         chunks=(1024,))
        f.create_dataset("hidden_states", shape=(0, N_LAYERS, hidden_dim),
                         maxshape=(None, N_LAYERS, hidden_dim), dtype="float16",
                         chunks=(64, N_LAYERS, hidden_dim))
    return f


def append_store(f, hadm_ids, mat):
    n0 = f["hadm_id"].shape[0]
    k = len(hadm_ids)
    f["hadm_id"].resize(n0 + k, axis=0)
    f["hadm_id"][n0:] = hadm_ids
    f["hidden_states"].resize(n0 + k, axis=0)
    f["hidden_states"][n0:] = mat
    f.flush()  # flush every batch so a crash loses at most one batch


def iter_batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def load_notes(notes_path, hadm_ids):
    # First note per admission (sorted by note_seq), same as the teacher pilot.
    notes = pd.read_csv(Path(notes_path) / "discharge.csv.gz",
                        usecols=["hadm_id", "note_seq", "text"], low_memory=False)
    notes = notes[notes["hadm_id"].isin(hadm_ids)].sort_values(["hadm_id", "note_seq"])
    return notes.groupby("hadm_id")["text"].first().to_dict()


def write_metadata(path, model_id, target, hidden_dim, total_layers, tokenizer, counts):
    meta = {
        "model_id": model_id,
        "layer_indices": target,
        "layer_indices_note": (
            f"0-indexed decoder layers; residual-stream output of each (pre final RMSNorm). "
            f"Model has {total_layers} decoder layers; we keep the last {N_LAYERS}."
        ),
        "hidden_dim": hidden_dim,
        "n_layers_extracted": N_LAYERS,
        "token_position": "last token (assistant generation anchor, add_generation_prompt=True)",
        "prompt_template": build_prompt(tokenizer, "{DISCHARGE_SUMMARY}"),
        "max_note_tokens": MAX_NOTE_TOKENS,
        "hidden_states_shape_per_admission": [N_LAYERS, hidden_dim],
        "dtype": "float16",
        "extraction_date": datetime.now().isoformat(timespec="seconds"),
        "counts_by_split": counts,
    }
    Path(path).write_text(json.dumps(meta, indent=2))


def main():
    global MAX_NOTE_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--notes-path", default="", help="dir with discharge.csv.gz on the GPU cluster")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--backup-dir", default="", help="copy each finished .h5 here (e.g. /data/...)")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-note-tokens", type=int, default=MAX_NOTE_TOKENS,
                    help="truncate each note to this many tokens before extraction")
    ap.add_argument("--limit", type=int, default=0, help="cap admissions per split (debug; 0=all)")
    args = ap.parse_args()

    MAX_NOTE_TOKENS = args.max_note_tokens  # truncate_note + write_metadata read this module global

    import os
    notes_path = args.notes_path or os.environ.get("MIMIC_NOTE_DIR", "")
    if not notes_path:
        sys.exit("ERROR: set --notes-path (or MIMIC_NOTE_DIR) to the dir with discharge.csv.gz")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading {args.model} (device_map=auto) ...", file=sys.stderr)
    model = load_model(args.model, args.dtype)
    hidden_dim = model.config.hidden_size
    total_layers = model.config.num_hidden_layers
    input_device = model.get_input_embeddings().weight.device
    target, captured, handles, state = register_hooks(model)
    print(f"hidden_dim={hidden_dim}  total_layers={total_layers}  "
          f"extracting decoder layers {target[0]}..{target[-1]}", file=sys.stderr)

    cohort = pd.read_parquet(args.cohort)

    from tqdm import tqdm

    counts = {}
    for split in splits:
        sub = cohort[cohort["split"] == split]
        hadm_all = list(sub["hadm_id"])
        if args.limit:
            hadm_all = hadm_all[:args.limit]

        out_path = out_dir / f"{split}.h5"
        f = open_store(str(out_path), hidden_dim)
        done = set(int(x) for x in f["hadm_id"][:])
        todo = [h for h in hadm_all if int(h) not in done]
        print(f"\n[{split}] {len(hadm_all)} admissions, {len(done)} already done, "
              f"{len(todo)} to extract -> {out_path}", file=sys.stderr)

        if todo:
            note_text = load_notes(notes_path, set(todo))
            n_missing = sum(1 for h in todo if not note_text.get(h, "").strip())
            if n_missing:
                print(f"[{split}] WARNING: {n_missing} admissions have no note text "
                      f"(extracting anyway on empty input)", file=sys.stderr)

            t0 = time.time()
            n_seen = 0
            pbar = tqdm(total=len(todo), desc=f"extract {split}", unit="adm")
            for batch in iter_batches(todo, args.batch_size):
                notes = [truncate_note(tokenizer, note_text.get(h, "")) for h in batch]
                prompts = [build_prompt(tokenizer, n) for n in notes]
                mat = extract_batch(model, tokenizer, prompts, target, captured,
                                    state, input_device)
                append_store(f, batch, mat)
                n_seen += len(batch)
                pbar.update(len(batch))
                pbar.set_postfix_str(f"{(time.time()-t0)/max(n_seen,1):.2f}s/adm")
            pbar.close()
            dt = time.time() - t0
            print(f"[{split}] extracted {n_seen} in {dt:.0f}s "
                  f"({dt/max(n_seen,1):.2f}s/adm)", file=sys.stderr)

        counts[split] = int(f["hadm_id"].shape[0])
        f.close()

        if args.backup_dir:
            import shutil
            bdir = Path(args.backup_dir)
            bdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_path, bdir / out_path.name)
            print(f"[{split}] backed up to {bdir / out_path.name}", file=sys.stderr)

    for h in handles:
        h.remove()

    write_metadata(out_dir / "metadata.json", args.model, target, hidden_dim,
                   total_layers, tokenizer, counts)
    print(f"\nDone. counts={counts}  metadata -> {out_dir / 'metadata.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
    main()

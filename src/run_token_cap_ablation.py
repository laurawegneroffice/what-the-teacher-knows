"""Does a longer discharge-summary token cap help the probes?
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import extract_hidden_states as ex
import train_probes as tp
import tune_probe_thresholds as ttp
from paths import DATA_ROOT, SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

MODEL = "Qwen/Qwen2.5-32B-Instruct"
FULL_HS = SCRATCH_ROOT + "/hidden_states"
ABLATION_HS = SCRATCH_ROOT + "/hidden_states_ablation"
ABLATION_PROBES = SCRATCH_ROOT + "/probes_ablation"
OUT_DIR = DATA_ROOT + "/icd-fairness-distillation/results"
SUBSET_N = 10000
SEED = 42
COLLAPSE_AUC = 0.55     # AUC below this at cap 3000 = "collapsed", watch for recovery
ALWAYS_WATCH = ["E785", "K219"]


# ---- subset selection (persisted so resumes use the identical subset) ----

def get_subset(cohort, ablation_hs):
    path = Path(ablation_hs) / "subset_hadm.json"
    if path.exists():
        d = json.loads(path.read_text())
        return [int(h) for h in d["train"]], [int(h) for h in d["val"]]
    train = cohort[cohort["split"] == "train"].sample(SUBSET_N, random_state=SEED)
    train_hadm = [int(h) for h in train["hadm_id"]]
    val_hadm = [int(h) for h in cohort[cohort["split"] == "val"]["hadm_id"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"train": train_hadm, "val": val_hadm, "seed": SEED}))
    return train_hadm, val_hadm


# ---- h5 helpers ----

def h5_hadm(path):
    if not Path(path).exists():
        return set()
    with h5py.File(path, "r") as f:
        if "hadm_id" not in f:
            return set()
        return set(int(x) for x in f["hadm_id"][:])


def subset_existing_h5(src, target_hadm, dst):
    """cap-3000 path: pull the target rows out of the full-cohort .h5 (no model needed)."""
    with h5py.File(src, "r") as f:
        src_hadm = [int(x) for x in f["hadm_id"][:]]
        idx_of = {h: i for i, h in enumerate(src_hadm)}
        sel = sorted(idx_of[h] for h in target_hadm if h in idx_of)
        missing = [h for h in target_hadm if h not in idx_of]
        hs = f["hidden_states"][sel]
        hd = np.array([src_hadm[i] for i in sel], dtype="int64")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(dst) + ".tmp"
    with h5py.File(tmp, "w") as g:    # write to tmp then rename -> atomic, resume-safe
        g.create_dataset("hadm_id", data=hd)
        g.create_dataset("hidden_states", data=hs)
    Path(tmp).replace(dst)
    return len(sel), len(missing)


# ---- extraction at a given cap (cap 6000/8000) reusing extract_hidden_states ----

class Extractor:
    """Loads Qwen once, lazily, and reuses it across whatever caps need extracting."""

    def __init__(self, notes_path, dtype):
        self.notes_path = notes_path
        self.dtype = dtype
        self.ready = False

    def _ensure(self, all_hadm):
        if self.ready:
            return
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        print("Loading Qwen2.5-32B for ablation extraction ...", file=sys.stderr)
        self.model = ex.load_model(MODEL, self.dtype)
        self.target, self.captured, self.handles, self.state = ex.register_hooks(self.model)
        self.input_device = self.model.get_input_embeddings().weight.device
        self.hidden_dim = self.model.config.hidden_size
        print(f"Loading notes for {len(all_hadm)} admissions ...", file=sys.stderr)
        self.note_text = ex.load_notes(self.notes_path, set(all_hadm))
        self.ready = True

    def extract(self, cap, hadm_list, dst, batch_size, all_hadm):
        self._ensure(all_hadm)
        ex.MAX_NOTE_TOKENS = cap     # the only knob: how many note tokens survive truncation
        f = ex.open_store(str(dst), self.hidden_dim)
        done = set(int(x) for x in f["hadm_id"][:])
        todo = [h for h in hadm_list if int(h) not in done]
        if not todo:
            f.close()
            return 0
        print(f"  cap {cap}: extracting {len(todo)} -> {dst} (batch {batch_size})", file=sys.stderr)
        t0, seen = time.time(), 0
        for batch in ex.iter_batches(todo, batch_size):
            notes = [ex.truncate_note(self.tok, self.note_text.get(h, "")) for h in batch]
            prompts = [ex.build_prompt(self.tok, n) for n in notes]
            mat = ex.extract_batch(self.model, self.tok, prompts, self.target, self.captured,
                                   self.state, self.input_device)
            ex.append_store(f, batch, mat)
            seen += len(batch)
            if seen % 500 < batch_size:
                print(f"    {seen}/{len(todo)}  ({(time.time()-t0)/seen:.2f}s/adm)", file=sys.stderr)
        f.close()
        return len(todo)


# ---- per-cap pipeline: ensure hidden states -> probes -> tune ----

def ensure_hidden_states(cap, train_hadm, val_hadm, args, extractor):
    cap_dir = Path(args.ablation_hs_dir) / f"cap_{cap}"
    train_h5, val_h5 = cap_dir / "train.h5", cap_dir / "val.h5"

    if cap == args.base_cap:
        # Baseline cap already extracted for the full cohort -- just subset it
        if h5_hadm(train_h5) < set(train_hadm):
            n, miss = subset_existing_h5(Path(args.full_hs_dir) / "train.h5", train_hadm, train_h5)
            print(f"  cap {cap}: subset train {n} rows ({miss} missing from full h5)", file=sys.stderr)
        if h5_hadm(val_h5) < set(val_hadm):
            n, miss = subset_existing_h5(Path(args.full_hs_dir) / "val.h5", val_hadm, val_h5)
            print(f"  cap {cap}: subset val {n} rows ({miss} missing from full h5)", file=sys.stderr)
    else:
        bs = {6000: args.batch_6000, 8000: args.batch_8000}.get(cap, args.batch_6000)
        all_hadm = list(train_hadm) + list(val_hadm)
        extractor.extract(cap, train_hadm, train_h5, bs, all_hadm)
        extractor.extract(cap, val_hadm, val_h5, bs, all_hadm)
    return cap_dir


def train_and_tune(cap, cap_hs_dir, args):
    probe_dir = Path(args.ablation_probes_dir) / f"cap_{cap}"
    tag = f"cap_{cap}"

    if (probe_dir / "metrics_val.json").exists():
        print(f"  cap {cap}: probes already trained, skipping", file=sys.stderr)
    else:
        pargs = tp.build_parser().parse_args([])
        pargs.hs_dir = str(cap_hs_dir)
        pargs.out_dir = args.ablation_probes_dir
        pargs.teacher_id = tag
        print(f"  cap {cap}: training 50 probes -> {probe_dir}", file=sys.stderr)
        tp.run(pargs)

    if (probe_dir / "tuned_thresholds.json").exists():
        print(f"  cap {cap}: thresholds already tuned, skipping", file=sys.stderr)
    else:
        targs = ttp.build_parser().parse_args([])
        targs.teacher_id = tag
        targs.probes_dir = args.ablation_probes_dir
        print(f"  cap {cap}: tuning thresholds", file=sys.stderr)
        ttp.run(targs)
    return probe_dir


# ---- comparison ----

def build_comparison(caps, probe_dirs, base_cap, train_hadm, val_hadm):
    agg, per_code_auc, per_code_f1t = {}, {}, {}
    for cap in caps:
        pdir = probe_dirs[cap]
        mv = json.loads((pdir / "metrics_val.json").read_text())
        mt = json.loads((pdir / "metrics_val_tuned.json").read_text())
        agg[cap] = {
            "mean_auc": mv["aggregate"]["mean_auc"],
            "micro_f1_0.5": mv["aggregate"]["micro_f1"],
            "macro_f1_0.5": mv["aggregate"]["macro_f1"],
            "micro_f1_tuned": mt["aggregate"]["tuned"]["micro_f1"],
            "macro_f1_tuned": mt["aggregate"]["tuned"]["macro_f1"],
        }
        for code, m in mt["per_code"].items():
            per_code_auc.setdefault(code, {})[cap] = m["auc"]
            per_code_f1t.setdefault(code, {})[cap] = m["f1_tuned"]

    auc_improve = {}
    if base_cap in caps:
        for code, by_cap in per_code_auc.items():
            base = by_cap.get(base_cap)
            if base is not None:
                auc_improve[code] = {cap: (by_cap[cap] - base) for cap in caps if cap in by_cap}

    collapse = {}
    for code, by_cap in per_code_auc.items():
        base = by_cap.get(base_cap)
        is_collapsed = (base is not None and base < COLLAPSE_AUC) or code in ALWAYS_WATCH
        if is_collapsed:
            collapse[code] = {cap: by_cap.get(cap) for cap in caps}

    return {
        "caps": caps, "base_cap": base_cap,
        "subset": {"n_train": len(train_hadm), "n_val": len(val_hadm), "seed": SEED},
        "aggregate": agg,
        "per_code_auc": per_code_auc,
        "per_code_f1_tuned": per_code_f1t,
        "auc_improvement_vs_base": auc_improve,
        "collapse_recovery": collapse,
    }


def fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def build_md(comp):
    caps = comp["caps"]
    base = comp["base_cap"]
    L = []
    A = L.append
    A("# Token-cap ablation\n")
    A(f"Probe quality vs discharge-summary truncation cap, on a fixed subset "
      f"({comp['subset']['n_train']:,} train + {comp['subset']['n_val']:,} val, seed "
      f"{comp['subset']['seed']}). Same subset at every cap, so differences are purely "
      "context length.\n")

    A("## Aggregate (val)\n")
    A("| Cap | mean AUC | micro-F1 @0.5 | micro-F1 tuned | macro-F1 @0.5 | macro-F1 tuned |")
    A("|---:|---:|---:|---:|---:|---:|")
    for cap in caps:
        a = comp["aggregate"][cap]
        A(f"| {cap:,} | {fmt(a['mean_auc'])} | {fmt(a['micro_f1_0.5'])} | "
          f"{fmt(a['micro_f1_tuned'])} | {fmt(a['macro_f1_0.5'])} | {fmt(a['macro_f1_tuned'])} |")
    A("")

    # verdict
    if base in caps:
        ab = comp["aggregate"][base]
        for cap in caps:
            if cap == base:
                continue
            a = comp["aggregate"][cap]
            d_auc = a["mean_auc"] - ab["mean_auc"]
            d_micro = a["micro_f1_tuned"] - ab["micro_f1_tuned"]
            verdict = ("meaningful gain" if (d_auc > 0.01 or d_micro > 0.01)
                       else "minimal gain (longer context may not be worth it)")
            A(f"- **Cap {cap:,} vs {base:,}:** ΔmeanAUC {d_auc:+.4f}, "
              f"Δmicro-F1(tuned) {d_micro:+.4f} — {verdict}.")
        A("")

    A("## Collapsed probes at cap 3,000 (AUC recovery)\n")
    A("Codes with AUC < 0.55 at the baseline cap (plus E785/K219), and their AUC at each cap.\n")
    A("| Code | " + " | ".join(f"AUC @{c:,}" for c in caps) + " |")
    A("|---|" + "---:|" * len(caps))
    for code, by_cap in sorted(comp["collapse_recovery"].items()):
        A(f"| {code} | " + " | ".join(fmt(by_cap.get(c)) for c in caps) + " |")
    A("")

    A("## Per-code AUC and tuned F1 by cap\n")
    A("| Code | " + " | ".join(f"AUC @{c:,}" for c in caps) + " | "
      + " | ".join(f"F1t @{c:,}" for c in caps) + " |")
    A("|---|" + "---:|" * (2 * len(caps)))
    for code in sorted(comp["per_code_auc"]):
        aucs = comp["per_code_auc"][code]
        f1s = comp["per_code_f1_tuned"][code]
        A(f"| {code} | " + " | ".join(fmt(aucs.get(c)) for c in caps) + " | "
          + " | ".join(fmt(f1s.get(c)) for c in caps) + " |")
    A("")
    return "\n".join(L)


def run(args):
    caps = [int(c) for c in args.caps.split(",") if c.strip()]
    cohort = pd.read_parquet(args.cohort)
    train_hadm, val_hadm = get_subset(cohort, args.ablation_hs_dir)
    print(f"Subset: {len(train_hadm)} train + {len(val_hadm)} val; caps {caps}", file=sys.stderr)

    needs_extract = any(c != args.base_cap for c in caps)
    if needs_extract and not args.notes_path:
        sys.exit("ERROR: caps beyond the baseline need --notes-path (or MIMIC_NOTE_DIR) for extraction")
    extractor = Extractor(args.notes_path, args.dtype)

    probe_dirs = {}
    for cap in caps:                 # priority order: as given (default 3000, 6000, 8000)
        print(f"\n===== CAP {cap} =====", file=sys.stderr)
        t0 = time.time()
        cap_hs_dir = ensure_hidden_states(cap, train_hadm, val_hadm, args, extractor)
        probe_dirs[cap] = train_and_tune(cap, cap_hs_dir, args)
        print(f"cap {cap} done ({(time.time()-t0)/60:.1f} min)", file=sys.stderr)

    comp = build_comparison(caps, probe_dirs, args.base_cap, train_hadm, val_hadm)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "token_cap_ablation.json").write_text(json.dumps(comp, indent=2))
    (out_dir / "token_cap_ablation.md").write_text(build_md(comp))

    print("=" * 64)
    for cap in caps:
        a = comp["aggregate"][cap]
        print(f"  cap {cap:>5}: mean_auc={fmt(a['mean_auc'])}  "
              f"micro_tuned={fmt(a['micro_f1_tuned'])}  macro_tuned={fmt(a['macro_f1_tuned'])}")
    print(f"\nWrote {out_dir/'token_cap_ablation.json'}\n      {out_dir/'token_cap_ablation.md'}")
    return comp


def build_parser():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="3000,6000,8000", help="comma-separated, in priority order")
    ap.add_argument("--base-cap", type=int, default=3000, help="cap already extracted full-cohort")
    ap.add_argument("--notes-path", default=os.environ.get("MIMIC_NOTE_DIR", ""),
                    help="dir with discharge.csv.gz (needed for caps > base)")
    ap.add_argument("--full-hs-dir", default=FULL_HS, help="existing full-cohort hidden states")
    ap.add_argument("--ablation-hs-dir", default=ABLATION_HS)
    ap.add_argument("--ablation-probes-dir", default=ABLATION_PROBES)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--batch-6000", type=int, default=4)
    ap.add_argument("--batch-8000", type=int, default=2)
    ap.add_argument("--dtype", default="bfloat16")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

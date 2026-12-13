"""Matched control: unconstrained student distilled from HARD probe predictions.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd
from paths import SCRATCH_ROOT

SRC = Path(__file__).resolve().parent
PY = sys.executable
DEFAULT_PROBES_DIR = SCRATCH_ROOT + "/probes"
DEFAULT_OUT = SCRATCH_ROOT + "/student_baseline_hard"


def binarize(train_pred, thresholds_path, hard_path):
    df = pd.read_parquet(train_pred)
    for col in ("hadm_id", "code", "prob"):
        if col not in df.columns:
            sys.exit(f"ERROR: {train_pred} missing column '{col}'")
    thr = json.loads(Path(thresholds_path).read_text()) if Path(thresholds_path).exists() else {}
    if not thr:
        print(f"WARNING: {thresholds_path} missing/empty; binarizing at 0.5", file=sys.stderr)
    thr_per_row = df["code"].map(thr).fillna(0.5).astype(float)
    df["pred"] = (df["prob"] >= thr_per_row).astype(int)
    Path(hard_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(hard_path) + ".tmp"
    df[["hadm_id", "code", "pred"]].to_parquet(tmp, index=False)   # atomic write -> resume-safe
    Path(tmp).replace(hard_path)
    pos_rate = float(df["pred"].mean())
    print(f"  binarized -> {hard_path}  ({len(df):,} rows, positive-rate {pos_rate:.3f})", file=sys.stderr)


def run(args):
    tid = args.teacher_id
    pdir = Path(args.probes_dir) / tid
    train_pred = pdir / "predictions_train.parquet"
    thresholds = pdir / "tuned_thresholds.json"
    hard_path = pdir / "predictions_train_hard.parquet"
    out_root = Path(args.out_dir)
    marker = out_root / tid / "metrics.json"

    if not train_pred.exists():
        sys.exit(f"ERROR: {train_pred} not found (run train_probes for --teacher-id {tid} first)")

    notes_path = args.notes_path or os.environ.get("MIMIC_NOTE_DIR", "")

    print(f"Hard unconstrained control | teacher_id={tid} | max_length={args.max_length}")
    print(f"  soft labels  <- {hard_path} (col=pred)")
    print(f"  student      -> {out_root / tid}\n")

    if marker.exists():
        print(f"[SKIP] student already distilled (metrics.json exists at {marker})")
        return

    # 1. binarize (skip if present)
    if hard_path.exists():
        print(f"[skip binarize] {hard_path} exists", file=sys.stderr)
    elif args.dry_run:
        print(f"[dry-run] would binarize {train_pred} with {thresholds} -> {hard_path}", file=sys.stderr)
    else:
        binarize(train_pred, thresholds, hard_path)

    # 2. distil from the hard predictions
    if not notes_path:
        sys.exit("ERROR: --notes-path (or MIMIC_NOTE_DIR) required for the distillation step")
    cmd = [PY, str(SRC / "distill_to_modernbert.py"),
           "--teacher-id", tid,
           "--train-predictions", str(hard_path),
           "--soft-col", "pred",
           "--out-dir", str(out_root),
           "--probes-dir", str(args.probes_dir),   # unused (train-predictions overrides) but harmless
           "--notes-path", notes_path,
           "--max-length", str(args.max_length)]
    if args.student:
        cmd += ["--student", args.student]

    print(f"[distil] {shlex.join(cmd)}")
    if args.dry_run:
        print("[dry-run] not launching")
        return
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        sys.exit(f"distillation failed (exit {rc})")
    print(f"[DONE] hard unconstrained control -> {out_root / tid}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--notes-path", default=os.environ.get("MIMIC_NOTE_DIR", ""))
    ap.add_argument("--probes-dir", default=DEFAULT_PROBES_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--max-length", type=int, default=3000, help="must match the teacher's extraction cap")
    ap.add_argument("--student", default="", help="student model id (default: distill script's default)")
    ap.add_argument("--dry-run", action="store_true")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

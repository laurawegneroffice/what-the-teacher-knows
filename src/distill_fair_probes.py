"""Distillation under fairness constraints.
"""

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import fair_probes as fp
from paths import SCRATCH_ROOT

SRC = Path(__file__).resolve().parent
PY = sys.executable

DEFAULT_FAIR_DIR = SCRATCH_ROOT + "/fair_probes"
DEFAULT_OUT = SCRATCH_ROOT + "/student_fair"


def discover_combos(fair_dir):
    """Find (attr, constraint) pairs that have a fair train-prediction parquet."""
    combos = []
    for p in sorted(Path(fair_dir).glob("predictions_train_*.parquet")):
        mid = p.name[len("predictions_train_"):-len(".parquet")]
        for attr in fp.ALL_ATTRIBUTES:                 # match longest-known prefix (attrs contain "_")
            if mid.startswith(attr + "_"):
                constraint = mid[len(attr) + 1:]
                if constraint in fp.ALL_CONSTRAINTS:
                    combos.append((attr, constraint))
                break
    return combos


def run(args):
    fair_dir = Path(args.fair_dir) / args.teacher_id
    if not fair_dir.exists():
        sys.exit(f"ERROR: no fair_probes outputs at {fair_dir}")

    if args.all:
        combos = discover_combos(fair_dir)
        if not combos:
            sys.exit(f"ERROR: no predictions_train_*.parquet found in {fair_dir}")
    else:
        if not args.attribute or not args.constraint:
            sys.exit("ERROR: give --all, or both --attribute and --constraint")
        attr = fp.CANON.get(args.attribute, args.attribute)
        if attr not in fp.ALL_ATTRIBUTES or args.constraint not in fp.ALL_CONSTRAINTS:
            sys.exit(f"ERROR: attribute must be one of {fp.ALL_ATTRIBUTES}, "
                     f"constraint one of {fp.ALL_CONSTRAINTS}")
        combos = [(attr, args.constraint)]

    notes_path = args.notes_path or os.environ.get("MIMIC_NOTE_DIR", "")
    out_root = Path(args.out_dir) / args.teacher_id

    print(f"Fair distillation | teacher_id={args.teacher_id} | {len(combos)} combo(s) | "
          f"max_length={args.max_length}")
    print(f"  fair preds <- {fair_dir}")
    print(f"  students   -> {out_root}/<attr>_<constraint>\n")

    done, ran, skipped, failed = [], [], [], []
    for i, (attr, constraint) in enumerate(combos, 1):
        tag = f"{attr}_{constraint}"
        train_pred = fair_dir / f"predictions_train_{tag}.parquet"
        marker = out_root / tag / "metrics.json"
        bar = "=" * 70
        if marker.exists():
            print(f"{bar}\n[SKIP] {i}/{len(combos)} {tag} (metrics.json exists)\n{bar}")
            skipped.append(tag)
            continue
        if not train_pred.exists():
            print(f"{bar}\n[MISS] {i}/{len(combos)} {tag}: {train_pred} not found, skipping\n{bar}")
            failed.append(tag)
            continue
        if not notes_path:
            sys.exit("ERROR: --notes-path (or MIMIC_NOTE_DIR) required to distil")

        cmd = [PY, str(SRC / "distill_to_modernbert.py"),
               "--teacher-id", tag,
               "--train-predictions", str(train_pred),
               "--soft-col", "pred",
               "--out-dir", str(out_root),
               "--probes-dir", str(fair_dir),     # unused (train-predictions overrides) but harmless
               "--notes-path", notes_path,
               "--max-length", str(args.max_length)]
        if args.student:
            cmd += ["--student", args.student]
        print(f"{bar}\n[RUN ] {i}/{len(combos)} {tag}\n  {shlex.join(cmd)}\n{bar}")
        if args.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.run(cmd).returncode
        dur = (time.time() - t0) / 3600
        if rc != 0:
            print(f"[FAILED] {tag} (exit {rc}) after {dur:.1f}h")
            failed.append(tag)
            if not args.keep_going:
                sys.exit(f"Stopped at {tag}. Fix and re-run; completed combos skip. "
                         f"(use --keep-going to continue past failures)")
        else:
            print(f"[DONE ] {tag} in {dur:.1f}h")
            ran.append(tag)

    print(f"\n{'='*70}\nFair distillation summary ({args.teacher_id})")
    print(f"  ran:     {', '.join(ran) or 'none'}")
    print(f"  skipped: {', '.join(skipped) or 'none'}")
    if failed:
        print(f"  failed/missing: {', '.join(failed)}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--all", action="store_true", help="distil every available fair combo")
    ap.add_argument("--attribute", default="", help="single-combo mode (with --constraint)")
    ap.add_argument("--constraint", default="", choices=["", *fp.ALL_CONSTRAINTS])
    ap.add_argument("--notes-path", default=os.environ.get("MIMIC_NOTE_DIR", ""))
    ap.add_argument("--fair-dir", default=DEFAULT_FAIR_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--max-length", type=int, default=3000, help="must match the teacher's extraction cap")
    ap.add_argument("--student", default="", help="student model id (default: distill script's default)")
    ap.add_argument("--keep-going", action="store_true", help="continue past a failed combo")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without launching")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

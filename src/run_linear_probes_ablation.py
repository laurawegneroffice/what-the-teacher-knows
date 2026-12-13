"""Linear-probe ablation: train the linear probes, then tune their per-code thresholds.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from paths import SCRATCH_ROOT

SRC = Path(__file__).resolve().parent
PY = sys.executable
DEFAULT_HS_DIR = SCRATCH_ROOT + "/hidden_states"
DEFAULT_OUT = SCRATCH_ROOT + "/probes_linear"


def run(args):
    tid = args.teacher_id
    out_dir = Path(args.out_dir) / tid

    stages = [
        {"name": "train_probes (linear)",
         "markers": [out_dir / "predictions_val.parquet"],
         "cmd": [PY, str(SRC / "train_probes.py"), "--hs-dir", args.hs_dir,
                 "--out-dir", args.out_dir, "--teacher-id", tid, "--arch", "linear"]},
        {"name": "tune_probe_thresholds",
         "markers": [out_dir / "tuned_thresholds.json", out_dir / "metrics_val_tuned.json"],
         "cmd": [PY, str(SRC / "tune_probe_thresholds.py"), "--teacher-id", tid,
                 "--probes-dir", args.out_dir]},
    ]

    print(f"Linear-probe ablation | teacher_id={tid}")
    print(f"  hidden states <- {args.hs_dir}")
    print(f"  outputs       -> {out_dir}\n")

    for i, st in enumerate(stages, 1):
        bar = "=" * 70
        if all(Path(m).exists() for m in st["markers"]):
            print(f"{bar}\n[SKIP] {i}/{len(stages)} {st['name']} (outputs exist)\n{bar}")
            continue
        print(f"{bar}\n[RUN ] {i}/{len(stages)} {st['name']}\n  {shlex.join(st['cmd'])}\n{bar}")
        if args.dry_run:
            continue
        rc = subprocess.run(st["cmd"]).returncode
        if rc != 0:
            sys.exit(f"Stopped: '{st['name']}' failed (exit {rc}).")

    print(f"\nLinear-probe ablation done for {tid} -> {out_dir}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--hs-dir", default=DEFAULT_HS_DIR, help="dir with train.h5 / val.h5")
    ap.add_argument("--out-dir", default=DEFAULT_OUT, help="linear-probe output root")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without launching")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

"""Threshold tuning for the probes.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from paths import SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

DEFAULT_PROBES_DIR = SCRATCH_ROOT + "/probes"


def f1_pr_re(y, pred):
    from sklearn.metrics import f1_score, precision_score, recall_score
    return (float(f1_score(y, pred, zero_division=0)),
            float(precision_score(y, pred, zero_division=0)),
            float(recall_score(y, pred, zero_division=0)))


def best_threshold(prob, y, grid):
    # No positives -> F1 is 0 at any threshold; leave it at 0.5
    if y.sum() == 0:
        return 0.5, 0.0
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1, _, _ = f1_pr_re(y, (prob >= t).astype(int))
        if f1 > best_f1:           # ties -> lowest threshold (favours recall), fine for leveling up
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def make_log_grid(score_min, score_max, n=100):
    """Log-spaced threshold grid for score-compressed codes (a linear 0.05..0.95 grid never
    fires when scores top out at e.g. 4.7e-4). Grid is NOT rounded -- a 6e-8 threshold must
    survive to full precision."""
    if score_max > 1e-6:
        lo, hi = max(1e-12, float(score_min)), float(score_max)
    else:                                          # scores essentially all ~0 -> sweep the full range
        lo, hi = 1e-12, 1.0
    if hi <= lo:                                   # constant scores: no threshold helps, keep it valid
        hi = lo * 10.0
    return np.geomspace(lo, hi, n)


def choose_grid(p, args, linear_grid):
    """Per-code grid: log-spaced under --log-grid, or under --auto-log when the code's max score
    is below 0.01 (severe compression); otherwise the shared linear grid."""
    smax = float(p.max())
    if args.log_grid or (args.auto_log and smax < args.auto_log_max):
        return make_log_grid(float(p.min()), smax), "log"
    return linear_grid, "linear"


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def run(args):
    from sklearn.metrics import f1_score, roc_auc_score

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.probes_dir) / args.teacher_id
    pred_path = Path(args.predictions) if args.predictions else out_dir / "predictions_val.parquet"
    if not pred_path.exists():
        sys.exit(f"ERROR: no predictions at {pred_path}")

    codes = json.load(open(args.codes))
    order = [c["icd_code"] for c in codes]

    df = pd.read_parquet(pred_path)
    present = [c for c in order if c in set(df["code"].unique())]
    prob = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=present)
    label = df.pivot_table(index="hadm_id", columns="code", values="label").reindex(columns=present)
    P = prob.to_numpy(dtype=np.float32)
    Y = label.to_numpy(dtype=np.int8)

    linear_grid = np.round(np.arange(args.grid_min, args.grid_max + 1e-9, args.grid_step), 4)
    mode = "log" if args.log_grid else (f"auto-log(<{args.auto_log_max})" if args.auto_log else "linear")
    print(f"Tuning {len(present)} codes ({mode} grid) on {P.shape[0]} val admissions ...", file=sys.stderr)

    pred_05 = (P >= 0.5).astype(int)
    pred_tuned = np.zeros_like(pred_05)
    thresholds, per_code = {}, {}
    n_log = 0
    for j, code in enumerate(present):
        y, p = Y[:, j], P[:, j]
        grid_j, grid_type = choose_grid(p, args, linear_grid)
        n_log += int(grid_type == "log")
        t, _ = best_threshold(p, y, grid_j)
        thresholds[code] = t
        pred_tuned[:, j] = (p >= t).astype(int)

        f1_05, pr_05, re_05 = f1_pr_re(y, pred_05[:, j])
        f1_t, pr_t, re_t = f1_pr_re(y, pred_tuned[:, j])
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
        per_code[code] = {
            "n_pos": int(y.sum()), "auc": auc, "threshold": t,
            "grid": grid_type, "score_min": float(p.min()), "score_max": float(p.max()),
            "f1_at_0.5": f1_05, "precision_at_0.5": pr_05, "recall_at_0.5": re_05,
            "f1_tuned": f1_t, "precision_tuned": pr_t, "recall_tuned": re_t,
            "f1_gain": f1_t - f1_05,
        }

    def agg(pred):
        return {"micro_f1": float(f1_score(Y, pred, average="micro", zero_division=0)),
                "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
                "mean_code_f1": float(np.mean([f1_pr_re(Y[:, j], pred[:, j])[0]
                                               for j in range(len(present))]))}

    metrics = {
        "teacher_id": args.teacher_id, "n_codes": len(present), "n_val": int(P.shape[0]),
        "grid": {"mode": mode, "n_codes_log_grid": n_log,
                 "linear": {"min": args.grid_min, "max": args.grid_max, "step": args.grid_step},
                 "log": {"points": 100, "auto_log_max": args.auto_log_max}},
        "tie_break": "lowest threshold among F1 ties",
        "aggregate": {"at_0.5": agg(pred_05), "tuned": agg(pred_tuned)},
        "per_code": per_code,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics_val_tuned.json").write_text(json.dumps(clean(metrics), indent=2))
    (out_dir / "tuned_thresholds.json").write_text(json.dumps(thresholds, indent=2))

    # ---- summary comparison to stdout ----
    a05, at = metrics["aggregate"]["at_0.5"], metrics["aggregate"]["tuned"]
    print("=" * 78)
    print(f"Per-code F1: threshold 0.5 vs tuned  (teacher_id={args.teacher_id})")
    print("=" * 78)
    print(f"{'code':8s} {'n_pos':>6s} {'auc':>6s} {'grid':>4s} {'thr':>9s} {'F1@0.5':>7s} "
          f"{'F1_tuned':>8s} {'gain':>7s}")
    for code in present:
        m = per_code[code]
        auc = "n/a" if math.isnan(m["auc"]) else f"{m['auc']:.3f}"
        thr = f"{m['threshold']:9.4f}" if m["threshold"] >= 1e-3 else f"{m['threshold']:9.2e}"
        print(f"{code:8s} {m['n_pos']:6d} {auc:>6s} {m['grid']:>4s} {thr} "
              f"{m['f1_at_0.5']:7.3f} {m['f1_tuned']:8.3f} {m['f1_gain']:+7.3f}")

    collapsed = sum(1 for m in per_code.values() if m["f1_at_0.5"] == 0.0)
    recovered = sum(1 for m in per_code.values() if m["f1_at_0.5"] == 0.0 and m["f1_tuned"] > 0.0)
    print("-" * 78)
    print(f"micro_f1     0.5={a05['micro_f1']:.4f}  ->  tuned={at['micro_f1']:.4f}")
    print(f"macro_f1     0.5={a05['macro_f1']:.4f}  ->  tuned={at['macro_f1']:.4f}")
    print(f"mean_code_f1 0.5={a05['mean_code_f1']:.4f}  ->  tuned={at['mean_code_f1']:.4f}")
    print(f"codes with F1=0 at 0.5: {collapsed}/{len(present)}  "
          f"(recovered to F1>0 by tuning: {recovered})")
    print(f"\nWrote {out_dir/'metrics_val_tuned.json'}\n      {out_dir/'tuned_thresholds.json'}")
    return metrics


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--probes-dir", default=DEFAULT_PROBES_DIR)
    ap.add_argument("--out-dir", default="", help="default: <probes-dir>/<teacher-id>")
    ap.add_argument("--predictions", default="", help="default: <out-dir>/predictions_val.parquet")
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--grid-min", type=float, default=0.05)
    ap.add_argument("--grid-max", type=float, default=0.95)
    ap.add_argument("--grid-step", type=float, default=0.01)
    ap.add_argument("--log-grid", action="store_true",
                    help="use a 100-point log-spaced per-code grid (down to the code's min score / "
                         "1e-12) instead of the linear grid -- recovers score-compressed codes")
    ap.add_argument("--auto-log", action="store_true",
                    help="use the log grid only for codes whose max score < --auto-log-max")
    ap.add_argument("--auto-log-max", type=float, default=0.01,
                    help="--auto-log threshold on a code's max score (default 0.01)")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

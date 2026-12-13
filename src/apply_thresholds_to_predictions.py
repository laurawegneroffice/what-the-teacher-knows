"""Apply per-code thresholds to a prediction set and score it. Reusable across models.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_pipeline as ev

REPO = Path(__file__).resolve().parent.parent


def run(args):
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    codes = [c["icd_code"] for c in json.load(open(args.codes))]

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        sys.exit(f"ERROR: predictions not found at {pred_path}")
    df = pd.read_parquet(pred_path)
    for col in ("hadm_id", "code", "prob"):
        if col not in df.columns:
            sys.exit(f"ERROR: predictions must be long format with column '{col}' (got {list(df.columns)})")

    prob_w = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=codes)
    hadm = [int(h) for h in prob_w.index]
    P = np.nan_to_num(prob_w.to_numpy(dtype=np.float32), nan=0.0)

    raw_thr = json.loads(Path(args.thresholds).read_text())
    if any(isinstance(v, dict) for v in raw_thr.values()):
        sys.exit("ERROR: thresholds JSON looks nested (per-group?). This script expects a flat "
                 "{code: threshold} map like tuned_thresholds.json")
    thr_vec = np.array([float(raw_thr.get(c, args.default_threshold)) for c in codes], dtype=np.float64)
    n_tuned = sum(1 for c in codes if c in raw_thr)

    cohort = pd.read_parquet(args.cohort)
    frame = cohort[cohort["split"] == args.split]
    if frame.empty:
        sys.exit(f"ERROR: no admissions in split '{args.split}'")
    label_of = {int(h): np.array(v, dtype=np.int8) for h, v in zip(frame["hadm_id"], frame["label_vector"])}

    keep = [i for i, h in enumerate(hadm) if h in label_of]
    if len(keep) < len(hadm):
        print(f"WARNING: {len(hadm)-len(keep)} predicted hadm_ids not in split '{args.split}', dropping",
              file=sys.stderr)
    hadm = [hadm[i] for i in keep]
    P = P[keep]
    true = np.array([label_of[h] for h in hadm], dtype=np.int8)
    pred = (P >= thr_vec).astype(int)

    per_code = {}
    for j, code in enumerate(codes):
        yj, pj = true[:, j], pred[:, j]
        auc = float(roc_auc_score(yj, P[:, j])) if len(np.unique(yj)) > 1 else float("nan")
        per_code[code] = {
            "threshold": float(thr_vec[j]),
            "f1": float(f1_score(yj, pj, zero_division=0)),
            "precision": float(precision_score(yj, pj, zero_division=0)),
            "recall": float(recall_score(yj, pj, zero_division=0)),
            "auc": auc,
            "n_pos": int(yj.sum()),
        }

    aggregate = ev.compute_block(true, pred, P)  # micro/macro-F1, mean AUC, P@5, P@8, n

    out = {
        "predictions": str(pred_path),
        "thresholds": str(args.thresholds),
        "split": args.split,
        "n_admissions": int(len(hadm)),
        "n_codes": len(codes),
        "n_codes_with_tuned_threshold": n_tuned,
        "default_threshold": args.default_threshold,
        "aggregate": aggregate,
        "per_code": per_code,
    }
    out_path = Path(args.out) if args.out else pred_path.parent / f"metrics_{args.split}_tuned.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ev.clean_nan(out), indent=2))

    a = aggregate
    print("=" * 64)
    print(f"Applied {n_tuned}/{len(codes)} tuned thresholds to {len(hadm)} {args.split} admissions")
    print(f"  micro_f1={ev.fmt(a['micro_f1'])}  macro_f1={ev.fmt(a['macro_f1'])}  "
          f"mean_auc={ev.fmt(a['mean_auc'])}  P@5={ev.fmt(a['p_at_5'])}  P@8={ev.fmt(a['p_at_8'])}")
    print(f"\nWrote {out_path}")
    return out


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="long-format parquet (hadm_id, code, prob)")
    ap.add_argument("--thresholds", required=True, help="flat {code: threshold} JSON")
    ap.add_argument("--split", default="test", help="cohort split for ground-truth labels")
    ap.add_argument("--out", default="", help="output JSON (default: <predictions dir>/metrics_<split>_tuned.json)")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--default-threshold", type=float, default=0.5,
                    help="threshold for codes absent from the thresholds JSON")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())

"""Bootstrap-CI metrics + per-code threshold tuning for the prompted teacher.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_pipeline as ev

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
CODES = REPO / "data" / "codes_top50.json"
METRICS = ["micro_f1", "macro_f1", "mean_auc", "p_at_5", "p_at_8"]
GRID = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 4)


def load_wide(path, n_codes):
    df = pd.read_parquet(path)
    hadm = [int(h) for h in df["hadm_id"]]
    pred = np.array([list(r) for r in df["pred_vector"]], dtype=np.int8)
    true = np.array([list(r) for r in df["true_vector"]], dtype=np.int8)
    # yes_scores carry None where the <answer> tag was missing -> treat as score 0
    prob = np.array([[0.0 if v is None else float(v) for v in row] for row in df["yes_scores"]],
                    dtype=np.float64)
    prob = np.nan_to_num(prob, nan=0.0)
    assert pred.shape[1] == n_codes, f"expected {n_codes} codes, got {pred.shape[1]}"
    return hadm, true, pred, prob


def fast_auc(prob_s, true_s):
    n = prob_s.shape[0]
    order = np.argsort(prob_s, axis=0)
    ranks = np.empty_like(order, dtype=np.float64)
    cols = np.arange(prob_s.shape[1])
    ranks[order, cols] = np.arange(1, n + 1)[:, None]
    pos = true_s == 1
    n_pos = pos.sum(0).astype(np.float64)
    n_neg = n - n_pos
    sum_pos = np.where(pos, ranks, 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auc = np.where((n_pos > 0) & (n_neg > 0), auc, np.nan)
    return float(np.nanmean(auc)) if np.isfinite(auc).any() else float("nan")


def summarize(true, pred, prob, n_boot, seed):
    """point (exact) + bootstrap SE and 95% CI for each aggregate metric."""
    point = ev.compute_block(true, pred, prob)
    N, C = true.shape
    tp = ((pred == 1) & (true == 1)).sum(1).astype(np.float64)
    fp = ((pred == 1) & (true == 0)).sum(1).astype(np.float64)
    fn = ((pred == 0) & (true == 1)).sum(1).astype(np.float64)
    TPm = ((pred == 1) & (true == 1)).astype(np.float64)
    FPm = ((pred == 1) & (true == 0)).astype(np.float64)
    FNm = ((pred == 0) & (true == 1)).astype(np.float64)
    k5, k8 = min(5, C), min(8, C)
    top = np.argsort(-prob, axis=1)[:, :k8]
    ttop = np.take_along_axis(true, top, axis=1)
    p5 = ttop[:, :k5].sum(1) / k5
    p8 = ttop[:, :k8].sum(1) / k8

    rng = np.random.default_rng(seed)
    acc = {m: [] for m in METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        TP, FP, FN = tp[idx].sum(), fp[idx].sum(), fn[idx].sum()
        den = 2 * TP + FP + FN
        acc["micro_f1"].append(2 * TP / den if den > 0 else 0.0)
        tpj, fpj, fnj = TPm[idx].sum(0), FPm[idx].sum(0), FNm[idx].sum(0)
        dj = 2 * tpj + fpj + fnj
        acc["macro_f1"].append(float(np.where(dj > 0, 2 * tpj / dj, 0.0).mean()))
        acc["mean_auc"].append(fast_auc(prob[idx], true[idx]))
        acc["p_at_5"].append(float(p5[idx].mean()))
        acc["p_at_8"].append(float(p8[idx].mean()))

    out = {}
    for m in METRICS:
        a = np.array(acc[m], dtype=np.float64)
        a = a[~np.isnan(a)]
        out[m] = {"point": point[m],
                  "se": float(a.std(ddof=1)) if len(a) else None,
                  "ci_lo": float(np.percentile(a, 2.5)) if len(a) else None,
                  "ci_hi": float(np.percentile(a, 97.5)) if len(a) else None}
    return out, int(N)


def run(args):
    from sklearn.metrics import f1_score

    codes = [c["icd_code"] for c in json.load(open(args.codes))]
    C = len(codes)
    pred_path = Path(args.predictions)
    if not pred_path.exists():
        sys.exit(f"ERROR: predictions not found at {pred_path}")
    hadm, true, pred_vec, prob = load_wide(pred_path, C)

    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.mode == "tune":
        thr = {}
        for j, code in enumerate(codes):
            y, p = true[:, j], prob[:, j]
            if y.sum() == 0:
                thr[code] = 0.5
                continue
            best, bt = -1.0, 0.5
            for t in GRID:
                f = f1_score(y, (p >= t).astype(int), zero_division=0)
                if f > best:
                    best, bt = f, float(t)
            thr[code] = bt
        out_path = Path(args.out) if args.out else RESULTS / "teacher_tuned_thresholds.json"
        out_path.write_text(json.dumps(thr, indent=2))
        print(f"Tuned {C} per-code thresholds on {len(hadm)} admissions (yes_scores, F1-optimal)")
        print(f"Wrote {out_path}")
        return thr

    # untuned / apply -> metrics with bootstrap CIs
    if args.mode == "untuned":
        pred = pred_vec
        tag = "untuned"
    else:  # apply
        if not args.thresholds:
            sys.exit("ERROR: --mode apply requires --thresholds")
        raw = json.loads(Path(args.thresholds).read_text())
        thr_vec = np.array([float(raw.get(c, 0.5)) for c in codes], dtype=np.float64)
        pred = (prob >= thr_vec).astype(int)
        tag = "tuned"

    summary, n = summarize(true, pred, prob, args.n_bootstrap, args.seed)
    payload = {"mode": args.mode, "split": args.split, "predictions": str(pred_path),
               "n_admissions": n, "n_codes": C, "n_bootstrap": args.n_bootstrap, "seed": args.seed,
               "thresholds": args.thresholds or None, "aggregate": summary}
    out_path = Path(args.out) if args.out else RESULTS / f"teacher_bootstrap_{args.split}_{tag}.json"
    out_path.write_text(json.dumps(ev.clean_nan(payload), indent=2))

    print(f"Teacher {tag} on {args.split} (n={n}):")
    for m in METRICS:
        s = summary[m]
        print(f"  {m:10s} {ev.fmt(s['point'])} [{ev.fmt(s['ci_lo'])}, {ev.fmt(s['ci_hi'])}]")
    print(f"Wrote {out_path}")
    return payload


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["untuned", "tune", "apply"])
    ap.add_argument("--predictions", required=True, help="wide-format teacher predictions parquet")
    ap.add_argument("--thresholds", default="", help="flat {code: threshold} JSON (for --mode apply)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--codes", default=str(CODES))
    ap.add_argument("--out", default="", help="override output path")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())

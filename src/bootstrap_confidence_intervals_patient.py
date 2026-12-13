"""Patient-clustered bootstrap 95% CIs (for headline CIs where clustering matters).

Resamples patients rather than admissions.
Each resample draws patients with replacement and retains all admissions belonging to
each sampled patient. This accounts for within-patient correlation in the test split
(35.5% of test patients contribute multiple admissions, mean 1.87, max 40).

PHI: predictions + labels only.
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
COHORT = REPO / "data" / "processed" / "cohort_split.parquet"
CODES = REPO / "data" / "codes_top50.json"


def auc_per_code(prob_s, true_s):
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
    return np.where((n_pos > 0) & (n_neg > 0), auc, np.nan)


def summarize(samples):
    a = np.asarray(samples, dtype=np.float64)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return {"point": None, "se": None, "ci_lo": None, "ci_hi": None}
    return {"se": float(a.std(ddof=1)),
            "ci_lo": float(np.percentile(a, 2.5)), "ci_hi": float(np.percentile(a, 97.5))}


def run(args):
    from sklearn.metrics import f1_score, roc_auc_score

    codes = [c["icd_code"] for c in json.load(open(args.codes))]
    C = len(codes)

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        sys.exit(f"ERROR: predictions not found at {pred_path}")
    df = pd.read_parquet(pred_path)
    pw = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=codes)
    hadm = [int(h) for h in pw.index]
    prob = np.nan_to_num(pw.to_numpy(dtype=np.float64), nan=0.0)

    thresholds = json.load(open(args.thresholds))
    thr = np.array([float(thresholds.get(c, 0.5)) for c in codes], dtype=np.float64)
    pred = (prob >= thr).astype(int)

    cohort = pd.read_parquet(args.cohort)
    split_admissions = cohort[cohort["split"] == args.split]
    hadm_to_subject = dict(zip(split_admissions["hadm_id"], split_admissions["subject_id"]))
    labels_dict = dict(zip(split_admissions["hadm_id"], split_admissions["label_vector"]))

    true = np.zeros((len(hadm), C), dtype=np.int8)
    subject_ids = np.zeros(len(hadm), dtype=np.int64)
    for i, h in enumerate(hadm):
        vec = labels_dict.get(h)
        if vec is not None:
            try:
                true[i] = np.array(vec, dtype=np.int8)
            except (ValueError, TypeError):
                for j, c in enumerate(codes):
                    if c in vec:
                        true[i, j] = 1
        subject_ids[i] = hadm_to_subject.get(h, -1)

    if (subject_ids == -1).any():
        sys.exit("ERROR: some admissions lack a subject_id in cohort")

    # Build patient -> admission indices mapping
    unique_patients = np.unique(subject_ids)
    patient_to_idx = {p: np.where(subject_ids == p)[0] for p in unique_patients}
    n_patients = len(unique_patients)

    N = len(hadm)
    print(f"N admissions: {N}, N unique patients: {n_patients}", file=sys.stderr)
    print(f"Mean admissions per patient: {N / n_patients:.3f}", file=sys.stderr)

    # ---- point estimates on full set ----
    TP = ((true == 1) & (pred == 1)).sum(axis=0)
    FP = ((true == 0) & (pred == 1)).sum(axis=0)
    FN = ((true == 1) & (pred == 0)).sum(axis=0)
    tp_total = int(TP.sum()); fp_total = int(FP.sum()); fn_total = int(FN.sum())
    micro_f1_point = 2 * tp_total / (2 * tp_total + fp_total + fn_total) if (2 * tp_total + fp_total + fn_total) > 0 else 0.0

    dj = 2 * TP + FP + FN
    f1_per_code = np.where(dj > 0, 2 * TP / dj, 0.0)
    macro_f1_point = float(f1_per_code.mean())

    auc_per_c = auc_per_code(prob, true)
    mean_auc_point = float(np.nanmean(auc_per_c)) if np.isfinite(auc_per_c).any() else float("nan")

    # P@5, P@8
    k5, k8 = 5, 8
    top = np.argsort(-prob, axis=1)[:, :k8]
    ttop = np.take_along_axis(true, top, axis=1)
    p5 = ttop[:, :k5].sum(1) / k5
    p8 = ttop[:, :k8].sum(1) / k8
    p5_point = float(p5.mean())
    p8_point = float(p8.mean())

    point = {
        "micro_f1": micro_f1_point,
        "macro_f1": macro_f1_point,
        "mean_auc": mean_auc_point,
        "p_at_5": p5_point,
        "p_at_8": p8_point,
    }

    # per-admission TP/FP/FN for fast bootstrap
    TP_admin = ((true == 1) & (pred == 1)).astype(np.int32)
    FP_admin = ((true == 0) & (pred == 1)).astype(np.int32)
    FN_admin = ((true == 1) & (pred == 0)).astype(np.int32)

    pc_point = {c: {"f1": float(f1_per_code[j]),
                    "auc": float(auc_per_c[j]) if not np.isnan(auc_per_c[j]) else None,
                    "n_pos": int(TP_admin[:, j].sum() + FN_admin[:, j].sum())}
                for j, c in enumerate(codes)}

    # ---- patient-clustered bootstrap ----
    rng = np.random.default_rng(args.seed)
    agg = {k: [] for k in ("micro_f1", "macro_f1", "mean_auc", "p_at_5", "p_at_8")}
    pc_f1 = np.empty((args.n_bootstrap, C))
    pc_auc = np.empty((args.n_bootstrap, C))

    for b in range(args.n_bootstrap):
        # Sample patients with replacement, retain all admissions per patient
        sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)
        idx = np.concatenate([patient_to_idx[p] for p in sampled_patients])

        TP_b = TP_admin[idx].sum(0)
        FP_b = FP_admin[idx].sum(0)
        FN_b = FN_admin[idx].sum(0)

        tp_b = int(TP_b.sum()); fp_b = int(FP_b.sum()); fn_b = int(FN_b.sum())
        den = 2 * tp_b + fp_b + fn_b
        agg["micro_f1"].append(2 * tp_b / den if den > 0 else 0.0)

        dj = 2 * TP_b + FP_b + FN_b
        f1j = np.where(dj > 0, 2 * TP_b / dj, 0.0)
        pc_f1[b] = f1j
        agg["macro_f1"].append(float(f1j.mean()))

        aucv = auc_per_code(prob[idx], true[idx])
        pc_auc[b] = aucv
        agg["mean_auc"].append(float(np.nanmean(aucv)) if np.isfinite(aucv).any() else float("nan"))

        agg["p_at_5"].append(float(p5[idx].mean()))
        agg["p_at_8"].append(float(p8[idx].mean()))

        if (b + 1) % 100 == 0:
            print(f"  {b + 1}/{args.n_bootstrap}", file=sys.stderr)

    aggregate = {}
    for k in ("micro_f1", "macro_f1", "mean_auc", "p_at_5", "p_at_8"):
        s = summarize(agg[k])
        s["point"] = point[k]
        aggregate[k] = s

    per_code = {}
    for j, c in enumerate(codes):
        f1s = summarize(pc_f1[:, j])
        aucs = summarize(pc_auc[:, j])
        f1s["point"] = pc_point[c]["f1"]
        aucs["point"] = pc_point[c]["auc"]
        per_code[c] = {"f1": f1s, "auc": aucs, "n_pos": pc_point[c]["n_pos"]}

    label = args.label or "Model"
    out = {"label": label, "predictions": str(pred_path), "thresholds": str(args.thresholds),
           "split": args.split, "n_admissions": N, "n_patients": n_patients, "n_codes": C,
           "n_bootstrap": args.n_bootstrap, "seed": args.seed,
           "resampling": "patient-clustered",
           "aggregate": aggregate, "per_code": per_code}
    out_path = Path(args.out) if args.out else pred_path.parent / f"bootstrap_{args.split}_patient.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ev.clean_nan(out), indent=2))

    print("=" * 84)
    print(f"{label}:")
    for k, name in [("micro_f1", "micro-F1"), ("macro_f1", "macro-F1"), ("mean_auc", "mean AUC"),
                    ("p_at_5", "P@5"), ("p_at_8", "P@8")]:
        m = aggregate[k]
        print(f"  {name}: {m['point']:.4f} [{m['ci_lo']:.4f}, {m['ci_hi']:.4f}]")
    print(f"\nWrote {out_path}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="long-format parquet (hadm_id, code, prob)")
    ap.add_argument("--thresholds", required=True, help="flat {code: threshold} JSON")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="default: <predictions dir>/bootstrap_<split>_patient.json")
    ap.add_argument("--label", default="")
    ap.add_argument("--cohort", default=str(COHORT))
    ap.add_argument("--codes", default=str(CODES))
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())

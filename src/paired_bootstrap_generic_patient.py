"""Patient-clustered paired-difference bootstrap between two prediction sets on test.

Generic version of paired_bootstrap_student_vs_probes_patient.py. Takes CLI arguments for
two prediction files plus threshold files instead of hardcoding student vs probes.

Both models scored at their per-code tuned thresholds. Patient-clustered resampling: each
iteration draws n_patients patients with replacement and retains all admissions per patient.
The same resampled index set is applied to both prediction sets. Reports differences as
A minus B.
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
from paths import DATA_ROOT

REPO = Path(DATA_ROOT + "/icd-fairness-distillation")
CODES_PATH = REPO / "data" / "codes_top50.json"
COHORT_PATH = REPO / "data" / "processed" / "cohort_split.parquet"


def load_wide_from_long(long_path, codes):
    df = pd.read_parquet(long_path)
    wide = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=codes)
    return wide


def compute_auc(prob, true):
    n = prob.shape[0]
    order = np.argsort(prob, axis=0)
    ranks = np.empty_like(order, dtype=np.float64)
    cols = np.arange(prob.shape[1])
    ranks[order, cols] = np.arange(1, n + 1)[:, None]
    pos = true == 1
    n_pos = pos.sum(0).astype(np.float64)
    n_neg = n - n_pos
    sum_pos = np.where(pos, ranks, 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auc = np.where((n_pos > 0) & (n_neg > 0), auc, np.nan)
    return float(np.nanmean(auc))


def compute_metrics(prob, true, thr):
    pred = (prob >= thr[None, :]).astype(np.int8)
    tp = int(((true == 1) & (pred == 1)).sum())
    fp = int(((true == 0) & (pred == 1)).sum())
    fn = int(((true == 1) & (pred == 0)).sum())
    micro = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    n_codes = prob.shape[1]
    macro_scores = []
    for c in range(n_codes):
        y = true[:, c]
        p = pred[:, c]
        if y.sum() == 0 and p.sum() == 0:
            continue
        f = f1_score(y, p, zero_division=0)
        macro_scores.append(f)
    macro = float(np.mean(macro_scores)) if macro_scores else 0.0
    auc = compute_auc(prob, true)
    return {"micro_f1": float(micro), "macro_f1": float(macro), "mean_auc": auc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-a", required=True)
    ap.add_argument("--thresholds-a", required=True)
    ap.add_argument("--predictions-b", required=True)
    ap.add_argument("--thresholds-b", required=True)
    ap.add_argument("--label-a", required=True)
    ap.add_argument("--label-b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--codes", default=str(CODES_PATH))
    ap.add_argument("--cohort", default=str(COHORT_PATH))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    codes = [c["icd_code"] for c in json.load(open(args.codes))]

    a_thr_dict = json.load(open(args.thresholds_a))
    b_thr_dict = json.load(open(args.thresholds_b))
    a_thr = np.array([a_thr_dict[c] for c in codes], dtype=np.float64)
    b_thr = np.array([b_thr_dict[c] for c in codes], dtype=np.float64)

    a_wide = load_wide_from_long(args.predictions_a, codes)
    b_wide = load_wide_from_long(args.predictions_b, codes)

    # Load labels from cohort (using label_vector column)
    cohort = pd.read_parquet(args.cohort)
    cohort_split = cohort[cohort["split"] == args.split]
    labels_dict = dict(zip(cohort_split["hadm_id"], cohort_split["label_vector"]))
    common_hadms = a_wide.index.intersection(b_wide.index)
    labels_array = np.zeros((len(common_hadms), len(codes)), dtype=np.int8)
    for i, h in enumerate(common_hadms):
        v = labels_dict.get(h)
        if v is not None:
            try:
                labels_array[i] = np.array(v, dtype=np.int8)
            except (ValueError, TypeError):
                for j, c in enumerate(codes):
                    if c in v:
                        labels_array[i, j] = 1
    labels_wide = pd.DataFrame(labels_array, index=common_hadms, columns=codes)

    common = a_wide.index.intersection(b_wide.index).intersection(labels_wide.index)
    a_wide = a_wide.loc[common]
    b_wide = b_wide.loc[common]
    labels_wide = labels_wide.loc[common]
    print(f"Common hadm_ids: {len(common):,}")

    cohort = pd.read_parquet(args.cohort)
    cohort_split = cohort[cohort["split"] == args.split]
    hadm_to_patient = dict(zip(cohort_split["hadm_id"], cohort_split["subject_id"]))
    hadms = a_wide.index.to_numpy()
    patients = np.array([hadm_to_patient[h] for h in hadms])
    unique_patients = np.unique(patients)
    patient_to_indices = {p: np.where(patients == p)[0] for p in unique_patients}
    print(f"Unique patients: {len(unique_patients):,}, mean admissions per patient: {len(hadms) / len(unique_patients):.2f}")

    prob_a = a_wide.to_numpy(np.float64)
    prob_b = b_wide.to_numpy(np.float64)
    labels = labels_wide.to_numpy(np.int8)

    metrics_a = compute_metrics(prob_a, labels, a_thr)
    metrics_b = compute_metrics(prob_b, labels, b_thr)

    print(f"\nPoint {args.label_a}: {metrics_a}")
    print(f"Point {args.label_b}: {metrics_b}")

    diff_point = {k: metrics_a[k] - metrics_b[k] for k in metrics_a}
    print(f"Diff {args.label_a} - {args.label_b}: {diff_point}\n")

    rng = np.random.default_rng(args.seed)
    diffs_boot = {"micro_f1": [], "macro_f1": [], "mean_auc": []}

    for b in range(args.n_bootstrap):
        sampled_patients = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        sampled_indices = np.concatenate([patient_to_indices[p] for p in sampled_patients])
        m_a = compute_metrics(prob_a[sampled_indices], labels[sampled_indices], a_thr)
        m_b = compute_metrics(prob_b[sampled_indices], labels[sampled_indices], b_thr)
        for k in diffs_boot:
            diffs_boot[k].append(m_a[k] - m_b[k])
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b+1}/{args.n_bootstrap}")

    result = {
        "n_admissions": len(common),
        "n_patients": len(unique_patients),
        "n_bootstrap": args.n_bootstrap,
        "label_a": args.label_a,
        "label_b": args.label_b,
        "predictions_a": args.predictions_a,
        "predictions_b": args.predictions_b,
        "point_a": metrics_a,
        "point_b": metrics_b,
        "diff_point": diff_point,
        "diff_ci": {},
    }
    for k, values in diffs_boot.items():
        arr = np.array(values)
        result["diff_ci"][k] = {
            "point": diff_point[k],
            "ci_lo": float(np.percentile(arr, 2.5)),
            "ci_hi": float(np.percentile(arr, 97.5)),
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {args.out}")
    print(f"Differences ({args.label_a} minus {args.label_b}):")
    for k, v in result["diff_ci"].items():
        print(f"  {k}: {v['point']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}]")


if __name__ == "__main__":
    main()
    main()

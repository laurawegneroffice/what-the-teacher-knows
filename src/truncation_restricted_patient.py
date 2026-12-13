"""Patient-clustered restricted truncation analysis on test.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent
COHORT_PATH = REPO / "data" / "processed" / "cohort_split.parquet"
OFFSETS_PATH = REPO / "results" / "diagnosis_offsets_per_admission.parquet"
CODES_PATH = REPO / "data" / "codes_top50.json"
CAP = 3000
N_BOOT = 1000
SEED = 42
BINS = [(1, 2), (3, 4), (5, 6), (7, 100)]


def mean_auc_tie_aware(true, prob, code_indices):
    """Tie-aware mean AUC across specified code indices."""
    if len(code_indices) == 0:
        return 0.0
    aucs = []
    for c in code_indices:
        y = true[:, c]
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = rankdata(prob[:, c], method="average")
        sum_pos = ranks[y == 1].sum()
        aucs.append((sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(aucs)) if aucs else 0.0


def micro_f1_on_indices(true, pred, code_indices):
    if len(code_indices) == 0:
        return 0.0
    t = true[:, code_indices]
    p = pred[:, code_indices]
    tp = int(((t == 1) & (p == 1)).sum())
    fp = int(((t == 0) & (p == 1)).sum())
    fn = int(((t == 1) & (p == 0)).sum())
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    pr = tp / (tp + fp)
    r = tp / (tp + fn)
    return 2 * pr * r / (pr + r) if pr + r > 0 else 0.0


def get_evaluable_intersection(true_kept, true_cut):
    """Codes with both classes present in both groups."""
    n_codes = true_kept.shape[1]
    inter = []
    for c in range(n_codes):
        k_ok = 0 < true_kept[:, c].sum() < len(true_kept)
        c_ok = 0 < true_cut[:, c].sum() < len(true_cut)
        if k_ok and c_ok:
            inter.append(c)
    return inter


def standardized_gap(true, prob, pred, kept_mask, cut_mask, n_codes_arr, bins=BINS):
    """Compute standardized AUC and F1 gaps on one sample (full or bootstrap)."""
    # Per-bin data
    bin_info = {}
    for lo, hi in bins:
        b_label = f"{lo}-{hi if hi < 100 else 'plus'}"
        bin_mask = (n_codes_arr >= lo) & (n_codes_arr <= hi)
        kept_bin_mask = bin_mask & kept_mask
        cut_bin_mask = bin_mask & cut_mask
        n_kept = int(kept_bin_mask.sum())
        n_cut = int(cut_bin_mask.sum())
        if n_kept < 20 or n_cut < 20:
            bin_info[b_label] = None
            continue
        t_kept = true[kept_bin_mask]
        p_kept = prob[kept_bin_mask]
        pr_kept = pred[kept_bin_mask]
        t_cut = true[cut_bin_mask]
        p_cut = prob[cut_bin_mask]
        pr_cut = pred[cut_bin_mask]
        inter = get_evaluable_intersection(t_kept, t_cut)
        bin_info[b_label] = {
            "n_kept": n_kept,
            "n_cut": n_cut,
            "t_kept": t_kept, "p_kept": p_kept, "pr_kept": pr_kept,
            "t_cut": t_cut, "p_cut": p_cut, "pr_cut": pr_cut,
            "inter": inter,
        }

    # Compute weights based on cut totals
    total_cut = sum(v["n_cut"] for v in bin_info.values() if v is not None)
    if total_cut == 0:
        return None, None

    kept_auc_std = 0.0
    cut_auc_std = 0.0
    kept_f1_std = 0.0
    cut_f1_std = 0.0
    for b_label, v in bin_info.items():
        if v is None:
            continue
        w = v["n_cut"] / total_cut
        kept_auc_std += w * mean_auc_tie_aware(v["t_kept"], v["p_kept"], v["inter"])
        cut_auc_std += w * mean_auc_tie_aware(v["t_cut"], v["p_cut"], v["inter"])
        kept_f1_std += w * micro_f1_on_indices(v["t_kept"], v["pr_kept"], v["inter"])
        cut_f1_std += w * micro_f1_on_indices(v["t_cut"], v["pr_cut"], v["inter"])

    return (kept_auc_std - cut_auc_std, kept_f1_std - cut_f1_std,
            kept_auc_std, cut_auc_std, kept_f1_std, cut_f1_std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--tuned-thresholds", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--label-column", default="label_vector", help="cohort column with per-admission label vector")
    ap.add_argument("--cohort", default=str(COHORT_PATH))
    ap.add_argument("--offsets", default=str(OFFSETS_PATH))
    ap.add_argument("--codes", default=str(CODES_PATH))
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--n-bootstrap", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print(f"Loading cohort ({args.split} split)...", file=sys.stderr)
    cohort = pd.read_parquet(args.cohort)
    split_admissions = cohort[cohort["split"] == args.split].copy()
    print(f"  {args.split}: {len(split_admissions):,}", file=sys.stderr)

    print("Loading offsets...", file=sys.stderr)
    offsets = pd.read_parquet(args.offsets)

    print("Loading codes list...", file=sys.stderr)
    codes = [c["icd_code"] for c in json.load(open(args.codes))]

    print(f"Loading predictions from {args.predictions}...", file=sys.stderr)
    df = pd.read_parquet(args.predictions)
    prob_wide = df.pivot(index="hadm_id", columns="code", values="prob").reindex(columns=codes)

    print("Loading thresholds...", file=sys.stderr)
    thresholds_by_code = json.load(open(args.tuned_thresholds))
    thr_vec = np.array([thresholds_by_code[c] for c in codes], dtype=np.float64)

    # Filter to long notes with diagnosis section
    long_with_diag = offsets[
        (offsets["n_tokens"] > args.cap) & (offsets["has_diag_section"])
    ].copy()
    long_with_diag["kept"] = long_with_diag["diag_start_token"] <= args.cap

    # Restrict to admissions in split AND with long notes AND with predictions
    merged = split_admissions.merge(long_with_diag[["hadm_id", "kept"]], on="hadm_id")
    merged = merged[merged["hadm_id"].isin(prob_wide.index)]

    # Build label matrix and count codes
    hadm = merged["hadm_id"].values
    subject_ids = merged["subject_id"].values
    labels_dict = dict(zip(merged["hadm_id"], merged[args.label_column]))

    prob_arr = np.nan_to_num(prob_wide.loc[hadm].to_numpy(np.float64), nan=0.0)
    pred_arr = (prob_arr >= thr_vec).astype(np.int8)

    n_admin = len(hadm)
    true_arr = np.zeros((n_admin, len(codes)), dtype=np.int8)
    for i, h in enumerate(hadm):
        vec = labels_dict.get(h)
        if vec is None:
            continue
        try:
            true_arr[i] = np.array(vec, dtype=np.int8)
        except (ValueError, TypeError):
            for j, c in enumerate(codes):
                if c in vec:
                    true_arr[i, j] = 1

    n_codes_per_admin = true_arr.sum(axis=1)
    kept_mask = merged["kept"].values

    # Filter to admissions with 1+ codes (otherwise not in any bin)
    valid = n_codes_per_admin > 0
    if not valid.all():
        n_dropped = int((~valid).sum())
        print(f"  Dropped {n_dropped:,} admissions with 0 codes", file=sys.stderr)
        hadm = hadm[valid]
        subject_ids = subject_ids[valid]
        prob_arr = prob_arr[valid]
        pred_arr = pred_arr[valid]
        true_arr = true_arr[valid]
        n_codes_per_admin = n_codes_per_admin[valid]
        kept_mask = kept_mask[valid]

    n_admin = len(hadm)
    unique_patients = np.unique(subject_ids)
    n_patients = len(unique_patients)
    patient_to_idx = {p: np.where(subject_ids == p)[0] for p in unique_patients}

    print(f"\n=== Truncation cohort ===", file=sys.stderr)
    print(f"  {n_admin:,} eligible admissions from {n_patients:,} unique patients", file=sys.stderr)
    print(f"  {int(kept_mask.sum()):,} kept, {int((~kept_mask).sum()):,} cut", file=sys.stderr)

    cut_mask = ~kept_mask

    # Point estimates
    result = standardized_gap(true_arr, prob_arr, pred_arr,
                              kept_mask, cut_mask, n_codes_per_admin)
    if result is None:
        sys.exit("ERROR: no evaluable bins")
    auc_gap_pt, f1_gap_pt, kept_auc, cut_auc, kept_f1, cut_f1 = result

    print(f"\n=== Point estimates (full sample) ===", file=sys.stderr)
    print(f"  Standardized AUC: KEPT={kept_auc:.4f}, CUT={cut_auc:.4f}, gap={auc_gap_pt:+.4f}", file=sys.stderr)
    print(f"  Standardized F1:  KEPT={kept_f1:.4f}, CUT={cut_f1:.4f}, gap={f1_gap_pt:+.4f}", file=sys.stderr)

    # Patient-clustered bootstrap
    rng = np.random.default_rng(args.seed)
    auc_gaps = []
    f1_gaps = []
    print(f"\n=== Running {args.n_bootstrap} patient-clustered bootstrap replications ===", file=sys.stderr)
    for i in range(args.n_bootstrap):
        sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)
        idx = np.concatenate([patient_to_idx[p] for p in sampled_patients])
        boot_result = standardized_gap(
            true_arr[idx], prob_arr[idx], pred_arr[idx],
            kept_mask[idx], cut_mask[idx], n_codes_per_admin[idx]
        )
        if boot_result is None:
            continue
        auc_gaps.append(boot_result[0])
        f1_gaps.append(boot_result[1])
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{args.n_bootstrap}", file=sys.stderr)

    auc_gaps = np.array(auc_gaps)
    f1_gaps = np.array(f1_gaps)

    auc_ci = (float(np.percentile(auc_gaps, 2.5)), float(np.percentile(auc_gaps, 97.5)))
    f1_ci = (float(np.percentile(f1_gaps, 2.5)), float(np.percentile(f1_gaps, 97.5)))

    print(f"\n=== Patient-clustered bootstrap CIs ===", file=sys.stderr)
    print(f"  Standardized AUC gap: {auc_gap_pt:+.4f} [{auc_ci[0]:+.4f}, {auc_ci[1]:+.4f}]", file=sys.stderr)
    print(f"  Standardized F1 gap:  {f1_gap_pt:+.4f} [{f1_ci[0]:+.4f}, {f1_ci[1]:+.4f}]", file=sys.stderr)

    payload = {
        "cap": args.cap,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "split": args.split,
        "predictions_source": args.predictions,
        "thresholds_source": args.tuned_thresholds,
        "n_eligible_admissions": int(n_admin),
        "n_unique_patients": int(n_patients),
        "n_kept": int(kept_mask.sum()),
        "n_cut": int(cut_mask.sum()),
        "resampling": "patient-clustered",
        "methodology": "restricted (intersection of evaluable codes per bin); standardization to CUT distribution",
        "standardized": {
            "auc": {
                "kept_standardized": kept_auc,
                "cut_standardized": cut_auc,
                "point_diff": auc_gap_pt,
                "ci_lo": auc_ci[0],
                "ci_hi": auc_ci[1],
            },
            "f1": {
                "kept_standardized": kept_f1,
                "cut_standardized": cut_f1,
                "point_diff": f1_gap_pt,
                "ci_lo": f1_ci[0],
                "ci_hi": f1_ci[1],
            },
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

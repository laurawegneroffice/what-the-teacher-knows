"""Patient-clustered paired-difference bootstrap for primary student vs linear probes on test.

Both scored at their per-code tuned thresholds. Patient-clustered resampling: each iteration
draws n_patients patients with replacement and retains all admissions per patient. The same
resampled index set is applied to both prediction sets.
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
from paths import DATA_ROOT, SCRATCH_ROOT

REPO = Path(DATA_ROOT + "/icd-fairness-distillation")
CODES_PATH = REPO / "data/codes_top50.json"
COHORT_PATH = REPO / "data/processed/cohort_split.parquet"

STUDENT_PROB = Path(SCRATCH_ROOT + "/external_primary/predictions_test.parquet")
STUDENT_THR = Path(SCRATCH_ROOT + "/external_primary/tuned_thresholds.json")

PROBE_PROB = Path(SCRATCH_ROOT + "/probes_sklearn_linear_L2/qwen2.5-32b/predictions_test_long.parquet")
PROBE_THR = Path(SCRATCH_ROOT + "/probes_sklearn_linear_L2/qwen2.5-32b/tuned_thresholds.json")

OUT = REPO / "results/paired_bootstrap_student_vs_probes_patient.json"
N_BOOT = 1000
SEED = 42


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


def main():
    codes = [c["icd_code"] for c in json.load(open(CODES_PATH))]

    s_thr_dict = json.load(open(STUDENT_THR))
    p_thr_dict = json.load(open(PROBE_THR))
    s_thr = np.array([s_thr_dict[c] for c in codes], dtype=np.float64)
    p_thr = np.array([p_thr_dict[c] for c in codes], dtype=np.float64)

    s_wide = load_wide_from_long(STUDENT_PROB, codes)
    p_wide = load_wide_from_long(PROBE_PROB, codes)

    s_hadm = set(s_wide.index)
    p_hadm = set(p_wide.index)
    if s_hadm != p_hadm:
        only_s = s_hadm - p_hadm
        only_p = p_hadm - s_hadm
        print(f"ERROR: hadm_id sets differ")
        print(f"  Student: {len(s_hadm)}, Probes: {len(p_hadm)}")
        print(f"  Only in student: {len(only_s)}, Only in probes: {len(only_p)}")
        sys.exit(1)

    common = sorted(s_hadm)
    s_wide = s_wide.loc[common]
    p_wide = p_wide.loc[common]

    assert list(s_wide.index) == list(p_wide.index), "Reorder failed"
    print(f"Alignment check passed: {len(common)} admissions in both models, identical order", file=sys.stderr)

    s_prob = np.nan_to_num(s_wide.to_numpy(np.float64), nan=0.0)
    p_prob = np.nan_to_num(p_wide.to_numpy(np.float64), nan=0.0)

    cohort = pd.read_parquet(COHORT_PATH)
    test = cohort[cohort["split"] == "test"]
    labels_dict = dict(zip(test["hadm_id"], test["label_vector"]))
    hadm_to_subject = dict(zip(test["hadm_id"], test["subject_id"]))

    true = np.zeros((len(common), len(codes)), dtype=np.int8)
    subject_ids = np.zeros(len(common), dtype=np.int64)
    for i, h in enumerate(common):
        adm_labels = labels_dict.get(h)
        if adm_labels is not None:
            try:
                true[i] = np.array(adm_labels, dtype=np.int8)
            except (ValueError, TypeError):
                for j, c in enumerate(codes):
                    if c in adm_labels:
                        true[i, j] = 1
        subject_ids[i] = hadm_to_subject.get(h, -1)

    assert (subject_ids != -1).all(), "Some admissions lack subject_id"

    unique_patients = np.unique(subject_ids)
    patient_to_idx = {p: np.where(subject_ids == p)[0] for p in unique_patients}
    n_patients = len(unique_patients)

    print(f"Loaded {int(true.sum())} total positive labels, {n_patients} unique patients", file=sys.stderr)

    s_pred = (s_prob >= s_thr).astype(int)
    p_pred = (p_prob >= p_thr).astype(int)

    s_micro = f1_score(true, s_pred, average="micro", zero_division=0)
    p_micro = f1_score(true, p_pred, average="micro", zero_division=0)
    s_macro = f1_score(true, s_pred, average="macro", zero_division=0)
    p_macro = f1_score(true, p_pred, average="macro", zero_division=0)
    s_auc = compute_auc(s_prob, true)
    p_auc = compute_auc(p_prob, true)

    diff_micro_pt = s_micro - p_micro
    diff_macro_pt = s_macro - p_macro
    diff_auc_pt = s_auc - p_auc

    print(f"Student micro={s_micro:.4f}, probe micro={p_micro:.4f}, Diff={diff_micro_pt:+.4f}", file=sys.stderr)
    print(f"Student macro={s_macro:.4f}, probe macro={p_macro:.4f}, Diff={diff_macro_pt:+.4f}", file=sys.stderr)
    print(f"Student AUC={s_auc:.4f}, probe AUC={p_auc:.4f}, Diff={diff_auc_pt:+.4f}", file=sys.stderr)

    rng = np.random.default_rng(SEED)
    dm = np.zeros(N_BOOT)
    dM = np.zeros(N_BOOT)
    dA = np.zeros(N_BOOT)

    for i in range(N_BOOT):
        sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)
        idx = np.concatenate([patient_to_idx[p] for p in sampled_patients])
        t_b = true[idx]
        sp_b = s_prob[idx]
        pp_b = p_prob[idx]
        sd_b = s_pred[idx]
        pd_b = p_pred[idx]
        dm[i] = f1_score(t_b, sd_b, average="micro", zero_division=0) - f1_score(t_b, pd_b, average="micro", zero_division=0)
        dM[i] = f1_score(t_b, sd_b, average="macro", zero_division=0) - f1_score(t_b, pd_b, average="macro", zero_division=0)
        dA[i] = compute_auc(sp_b, t_b) - compute_auc(pp_b, t_b)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{N_BOOT}", file=sys.stderr)

    ci_micro = (float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5)))
    ci_macro = (float(np.percentile(dM, 2.5)), float(np.percentile(dM, 97.5)))
    ci_auc = (float(np.percentile(dA, 2.5)), float(np.percentile(dA, 97.5)))

    result = {
        "design": "patient-clustered paired-difference bootstrap; primary student minus linear probes at tuned thresholds",
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "n_admissions": int(len(common)),
        "n_patients": n_patients,
        "resampling": "patient-clustered",
        "student_point": {"micro_f1": float(s_micro), "macro_f1": float(s_macro), "mean_auc": float(s_auc)},
        "probe_point": {"micro_f1": float(p_micro), "macro_f1": float(p_macro), "mean_auc": float(p_auc)},
        "micro_f1_diff": {"point": float(diff_micro_pt), "ci_lo": ci_micro[0], "ci_hi": ci_micro[1]},
        "macro_f1_diff": {"point": float(diff_macro_pt), "ci_lo": ci_macro[0], "ci_hi": ci_macro[1]},
        "mean_auc_diff": {"point": float(diff_auc_pt), "ci_lo": ci_auc[0], "ci_hi": ci_auc[1]},
    }
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {OUT}", file=sys.stderr)
    print(f"Delta micro-F1: {diff_micro_pt:+.4f} [{ci_micro[0]:+.4f}, {ci_micro[1]:+.4f}]")
    print(f"Delta macro-F1: {diff_macro_pt:+.4f} [{ci_macro[0]:+.4f}, {ci_macro[1]:+.4f}]")
    print(f"Delta mean AUC: {diff_auc_pt:+.4f} [{ci_auc[0]:+.4f}, {ci_auc[1]:+.4f}]")


if __name__ == "__main__":
    main()
    main()

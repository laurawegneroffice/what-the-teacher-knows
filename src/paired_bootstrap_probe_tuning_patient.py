"""Patient-clustered paired-difference bootstrap for probe threshold-tuning contribution."""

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
PROB_PATH = Path(SCRATCH_ROOT + "/probes_sklearn_linear_L2/qwen2.5-32b/predictions_test_long.parquet")
THR_TUNED = Path(SCRATCH_ROOT + "/probes_sklearn_linear_L2/qwen2.5-32b/tuned_thresholds.json")
THR_FLAT = REPO / "results/flat_0.5_thresholds.json"
OUT = REPO / "results/paired_bootstrap_probe_tuning_contribution_patient.json"

N_BOOT = 1000
SEED = 42


def main():
    codes = [c["icd_code"] for c in json.load(open(CODES_PATH))]

    thr_tuned_dict = json.load(open(THR_TUNED))
    thr_flat_dict = json.load(open(THR_FLAT))
    thr_tuned = np.array([thr_tuned_dict[c] for c in codes], dtype=np.float64)
    thr_flat = np.array([thr_flat_dict[c] for c in codes], dtype=np.float64)

    df = pd.read_parquet(PROB_PATH)
    wide = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=codes)
    hadm_all = wide.index.to_numpy()
    prob = np.nan_to_num(wide.to_numpy(np.float64), nan=0.0)

    cohort = pd.read_parquet(COHORT_PATH)
    test = cohort[cohort["split"] == "test"]
    labels_dict = dict(zip(test["hadm_id"], test["label_vector"]))
    hadm_to_subject = dict(zip(test["hadm_id"], test["subject_id"]))

    true = np.zeros((len(hadm_all), len(codes)), dtype=np.int8)
    subject_ids = np.zeros(len(hadm_all), dtype=np.int64)
    for i, h in enumerate(hadm_all):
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

    print(f"Loaded {len(hadm_all)} admissions, {n_patients} unique patients", file=sys.stderr)

    pred_tuned = (prob >= thr_tuned).astype(int)
    pred_flat = (prob >= thr_flat).astype(int)
    p_micro_tuned = f1_score(true, pred_tuned, average="micro", zero_division=0)
    p_micro_flat = f1_score(true, pred_flat, average="micro", zero_division=0)
    p_macro_tuned = f1_score(true, pred_tuned, average="macro", zero_division=0)
    p_macro_flat = f1_score(true, pred_flat, average="macro", zero_division=0)
    diff_micro_pt = p_micro_tuned - p_micro_flat
    diff_macro_pt = p_macro_tuned - p_macro_flat

    print(f"Point tuned micro={p_micro_tuned:.4f}, flat={p_micro_flat:.4f}, diff={diff_micro_pt:.4f}", file=sys.stderr)
    print(f"Point tuned macro={p_macro_tuned:.4f}, flat={p_macro_flat:.4f}, diff={diff_macro_pt:.4f}", file=sys.stderr)

    rng = np.random.default_rng(SEED)
    dm = np.zeros(N_BOOT)
    dM = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)
        idx = np.concatenate([patient_to_idx[p] for p in sampled_patients])
        t_b = true[idx]
        dm[i] = (f1_score(t_b, pred_tuned[idx], average="micro", zero_division=0)
                 - f1_score(t_b, pred_flat[idx], average="micro", zero_division=0))
        dM[i] = (f1_score(t_b, pred_tuned[idx], average="macro", zero_division=0)
                 - f1_score(t_b, pred_flat[idx], average="macro", zero_division=0))
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{N_BOOT}", file=sys.stderr)

    ci_micro = (float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5)))
    ci_macro = (float(np.percentile(dM, 2.5)), float(np.percentile(dM, 97.5)))

    result = {
        "design": "patient-clustered paired-difference bootstrap; probe tuned minus fixed-0.5",
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "n_admissions": len(hadm_all),
        "n_patients": n_patients,
        "resampling": "patient-clustered",
        "micro_f1_diff": {"point": float(diff_micro_pt), "ci_lo": ci_micro[0], "ci_hi": ci_micro[1]},
        "macro_f1_diff": {"point": float(diff_macro_pt), "ci_lo": ci_macro[0], "ci_hi": ci_macro[1]},
    }
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {OUT}", file=sys.stderr)
    print(f"Delta micro-F1: {diff_micro_pt:.4f} [{ci_micro[0]:.4f}, {ci_micro[1]:.4f}]")
    print(f"Delta macro-F1: {diff_macro_pt:.4f} [{ci_macro[0]:.4f}, {ci_macro[1]:.4f}]")


if __name__ == "__main__":
    main()
    main()

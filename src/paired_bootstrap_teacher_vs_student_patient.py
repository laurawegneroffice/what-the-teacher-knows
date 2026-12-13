"""Patient-clustered paired-difference bootstrap for teacher vs primary student on the 2,000
teacher-evaluated admissions. Teacher outputs are binary per-code decisions with no probabilistic
score suitable for AUC, so this compares F1 only.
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


def load_student_binary(preds_path, thr_path, codes, hadm_ids):
    """Load student probabilities, apply per-code thresholds, subset to hadm_ids, return binary."""
    thr_dict = json.load(open(thr_path))
    thr = np.array([thr_dict[c] for c in codes], dtype=np.float64)
    df = pd.read_parquet(preds_path)
    wide = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=codes)
    wide = wide.loc[hadm_ids]  # subset to teacher's admissions
    prob = wide.to_numpy(np.float64)
    binary = (prob >= thr[None, :]).astype(np.int8)
    return binary


def load_teacher_binary(teacher_path, codes, hadm_ids):
    """Load teacher pred_vector, unpack to (n_admissions, 50) binary."""
    df = pd.read_parquet(teacher_path)
    df = df.set_index("hadm_id").loc[hadm_ids]
    binary = np.stack([np.array(v, dtype=np.int8) for v in df["pred_vector"]])
    return binary


def load_true(teacher_path, hadm_ids):
    df = pd.read_parquet(teacher_path)
    df = df.set_index("hadm_id").loc[hadm_ids]
    true = np.stack([np.array(v, dtype=np.int8) for v in df["true_vector"]])
    return true


def compute_f1_metrics(pred, true):
    tp = int(((true == 1) & (pred == 1)).sum())
    fp = int(((true == 0) & (pred == 1)).sum())
    fn = int(((true == 1) & (pred == 0)).sum())
    micro = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    n_codes = pred.shape[1]
    macro_scores = []
    for c in range(n_codes):
        y = true[:, c]
        p = pred[:, c]
        if y.sum() == 0 and p.sum() == 0:
            continue
        macro_scores.append(f1_score(y, p, zero_division=0))
    macro = float(np.mean(macro_scores)) if macro_scores else 0.0
    return {"micro_f1": float(micro), "macro_f1": float(macro)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-predictions", required=True)
    ap.add_argument("--student-predictions", required=True)
    ap.add_argument("--student-thresholds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--codes", default=str(CODES_PATH))
    ap.add_argument("--cohort", default=str(COHORT_PATH))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    codes = [c["icd_code"] for c in json.load(open(args.codes))]

    df_teacher = pd.read_parquet(args.teacher_predictions)
    hadm_ids = df_teacher["hadm_id"].to_numpy()
    print(f"Teacher covers {len(hadm_ids):,} admissions")

    teacher_binary = load_teacher_binary(args.teacher_predictions, codes, hadm_ids)
    student_binary = load_student_binary(args.student_predictions, args.student_thresholds, codes, hadm_ids)
    true = load_true(args.teacher_predictions, hadm_ids)

    # Patient clustering
    cohort = pd.read_parquet(args.cohort)
    cohort_split = cohort[cohort["split"] == args.split]
    hadm_to_patient = dict(zip(cohort_split["hadm_id"], cohort_split["subject_id"]))
    patients = np.array([hadm_to_patient[h] for h in hadm_ids])
    unique_patients = np.unique(patients)
    patient_to_indices = {p: np.where(patients == p)[0] for p in unique_patients}
    print(f"Unique patients: {len(unique_patients):,}, mean admissions per patient: {len(hadm_ids) / len(unique_patients):.2f}")

    teacher_metrics = compute_f1_metrics(teacher_binary, true)
    student_metrics = compute_f1_metrics(student_binary, true)
    diff_point = {k: student_metrics[k] - teacher_metrics[k] for k in teacher_metrics}
    print(f"\nTeacher: {teacher_metrics}")
    print(f"Student: {student_metrics}")
    print(f"Diff student - teacher: {diff_point}\n")

    rng = np.random.default_rng(args.seed)
    diffs_boot = {"micro_f1": [], "macro_f1": []}
    student_boot = {"micro_f1": [], "macro_f1": []}
    teacher_boot = {"micro_f1": [], "macro_f1": []}

    for b in range(args.n_bootstrap):
        sampled_patients = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        sampled_indices = np.concatenate([patient_to_indices[p] for p in sampled_patients])
        tm = compute_f1_metrics(teacher_binary[sampled_indices], true[sampled_indices])
        sm = compute_f1_metrics(student_binary[sampled_indices], true[sampled_indices])
        for k in diffs_boot:
            diffs_boot[k].append(sm[k] - tm[k])
            student_boot[k].append(sm[k])
            teacher_boot[k].append(tm[k])
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b+1}/{args.n_bootstrap}")

    def ci(values, point):
        arr = np.array(values)
        return {"point": point, "ci_lo": float(np.percentile(arr, 2.5)), "ci_hi": float(np.percentile(arr, 97.5))}

    result = {
        "n_admissions": int(len(hadm_ids)),
        "n_patients": int(len(unique_patients)),
        "n_bootstrap": args.n_bootstrap,
        "teacher": {k: ci(teacher_boot[k], teacher_metrics[k]) for k in teacher_metrics},
        "student": {k: ci(student_boot[k], student_metrics[k]) for k in student_metrics},
        "diff_student_minus_teacher": {k: ci(diffs_boot[k], diff_point[k]) for k in diffs_boot},
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {args.out}")
    print(f"Teacher on {len(hadm_ids)} admissions:")
    for k, v in result["teacher"].items():
        print(f"  {k}: {v['point']:.4f} [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]")
    print(f"Student on same {len(hadm_ids)} admissions:")
    for k, v in result["student"].items():
        print(f"  {k}: {v['point']:.4f} [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]")
    print(f"Differences (student minus teacher):")
    for k, v in result["diff_student_minus_teacher"].items():
        print(f"  {k}: {v['point']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}]")


if __name__ == "__main__":
    main()
    main()

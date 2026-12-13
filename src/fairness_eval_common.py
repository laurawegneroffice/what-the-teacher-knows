"""Shared helpers for the fairness tables and figures.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent

ATTRS = ["race", "insurance_group", "age_bucket", "language"]
CONSTRAINTS = ["demographic_parity", "equal_opportunity", "recall_min", "f1_diff"]
CONSTRAINT_VALUE = {"demographic_parity": 0.02, "equal_opportunity": 0.02,
                    "recall_min": 0.5, "f1_diff": 0.02}

# How each constraint reads a per-group block: (metric key, mode)
# "gap" -> max - min across groups (lower is better, requirement is <= value)
# "floor" -> min across groups (higher is better, requirement is >= value)
TARGET = {"demographic_parity": ("ppr", "gap"),
          "equal_opportunity": ("recall", "gap"),
          "f1_diff": ("f1", "gap"),
          "recall_min": ("recall", "floor")}

GROUP_ORDER = {
    "race": ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"],
    "insurance_group": ["Medicare", "Medicaid", "Private", "Other"],
    "age_bucket": ["18-40", "40-60", "60-80", "80+"],
    "language": ["English", "Non-English"],
}

ATTR_LABEL = {"race": "Race", "insurance_group": "Insurance",
              "age_bucket": "Age", "language": "Language"}
CONSTRAINT_LABEL = {"demographic_parity": "Demographic parity",
                    "equal_opportunity": "Equal opportunity",
                    "f1_diff": "F1 disparity",
                    "recall_min": "Minimum recall"}


def age_bucket(a):
    if a < 40:
        return "18-40"
    if a < 60:
        return "40-60"
    if a < 80:
        return "60-80"
    return "80+"


def attr_values(cohort, attribute):
    """hadm_id -> group name, for one protected attribute."""
    if attribute in ("age_bucket", "age"):
        return {int(h): age_bucket(a)
                for h, a in zip(cohort["hadm_id"], cohort["age_at_admission"])}
    col = {"race": "race_group", "insurance_group": "insurance_group",
           "language": "language_group"}[attribute]
    return {int(h): v for h, v in zip(cohort["hadm_id"].astype(int), cohort[col])}


def load_codes(codes_path=None):
    p = Path(codes_path) if codes_path else REPO / "data" / "codes_top50.json"
    return [c["icd_code"] for c in json.loads(Path(p).read_text())]


def load_split_labels(cohort_path, split):
    """Returns (cohort_df, {hadm: label vector}, {hadm: subject_id}) for one split."""
    cohort = pd.read_parquet(cohort_path)
    sub = cohort[cohort["split"] == split]
    label_of = {int(h): np.asarray(v, dtype=np.int8)
                for h, v in zip(sub["hadm_id"], sub["label_vector"])}
    subject_of = {int(h): int(s) for h, s in zip(sub["hadm_id"], sub["subject_id"])}
    return cohort, label_of, subject_of


def load_long(path, codes, value="prob"):
    """Long (hadm_id, code, <value>) parquet -> (hadm ids, matrix in codes order)."""
    df = pd.read_parquet(path)
    if value not in df.columns:
        raise ValueError(f"{path} has no '{value}' column (has {list(df.columns)})")
    wide = df.pivot_table(index="hadm_id", columns="code", values=value).reindex(columns=codes)
    hadm = np.array([int(h) for h in wide.index], dtype=np.int64)
    mat = wide.to_numpy(dtype=np.float64)
    return hadm, mat


def align(hadm, mat, label_of, subject_of):
    """Restrict a prediction matrix to admissions present in the split, and build the
    aligned label matrix, group-join key and patient id vector."""
    keep = np.array([h in label_of for h in hadm])
    hadm, mat = hadm[keep], mat[keep]
    true = np.stack([label_of[h] for h in hadm]).astype(np.int8)
    subjects = np.array([subject_of[h] for h in hadm], dtype=np.int64)
    return hadm, mat, true, subjects


def load_thresholds_json(path):
    """A fair_probes / fair_student_pathb thresholds_<attr>_<constraint>.json."""
    return json.loads(Path(path).read_text())


def apply_group_thresholds(prob, hadm, group_of, payload, codes):
    """Apply a fitted per-(code, group) threshold set to a split's probabilities.

    payload is the thresholds JSON. Its per_code[code]["thresholds"][group]["threshold_prob"]
    holds the probability-space cut fair_probes recovered for that group. An admission whose
    group has no fitted threshold (a group dropped for being too small) is masked out via the
    returned `valid` vector rather than silently scored at 0.5.

    Returns (pred, valid) with pred an int matrix and valid a boolean row mask.
    """
    per_code = payload.get("per_code") or payload.get("per_code_val")
    if per_code is None:
        raise ValueError("thresholds JSON has neither 'per_code' nor 'per_code_val'")

    garr = np.array([group_of.get(int(h)) for h in hadm], dtype=object)
    fitted_groups = set(payload.get("group_names") or [])
    valid = np.array([g in fitted_groups for g in garr]) if fitted_groups else np.ones(len(garr), bool)

    pred = np.zeros(prob.shape, dtype=np.int8)
    for j, code in enumerate(codes):
        entry = per_code.get(code)
        if entry is None:
            valid[:] = False          # a code with no fitted thresholds invalidates the config
            continue
        thr_by_group = entry.get("thresholds", {})
        col = np.full(len(garr), np.nan)
        for gname, t in thr_by_group.items():
            tp = t.get("threshold_prob")
            if tp is None or (isinstance(tp, float) and math.isnan(tp)):
                continue
            m = garr == gname
            if m.any():
                col[m] = float(tp)
        # Unfitted rows keep NaN -> predicted 0 and excluded by `valid`.
        with np.errstate(invalid="ignore"):
            pred[:, j] = np.where(np.isfinite(col), (prob[:, j] >= col).astype(np.int8), 0)
    return pred, valid


def per_group_metrics(true_j, pred_j, garr, groups):
    """Per-group f1/precision/recall/ppr/n_pos for ONE code."""
    out = {}
    for g in groups:
        m = garr == g
        if not m.any():
            continue
        y, p = true_j[m], pred_j[m]
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[g] = {"f1": f1, "precision": prec, "recall": rec,
                  "ppr": float(p.mean()), "n": int(m.sum()), "n_pos": int(y.sum())}
    return out


def constraint_metric(by_group, constraint):
    """The quantity a constraint targets, from a per-group block.

    Gap constraints return max - min; minimum recall returns the floor. Recall-based
    constraints only count groups that have positives, matching fair_probes.disparity().
    Returns NaN when fewer than the required number of groups are estimable.
    """
    key, mode = TARGET[constraint]
    if key == "recall":
        vals = [b[key] for b in by_group.values() if b.get("n_pos", 1) > 0]
    else:
        vals = [b[key] for b in by_group.values()]
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan")
    if mode == "floor":
        return float(min(vals))
    return float(max(vals) - min(vals)) if len(vals) > 1 else 0.0


def min_group_f1(by_group):
    """Lowest group's F1 for one code (the levelling-up / levelling-down quantity)."""
    vals = [b["f1"] for b in by_group.values()
            if b["f1"] is not None and not (isinstance(b["f1"], float) and math.isnan(b["f1"]))]
    return float(min(vals)) if vals else float("nan")


def satisfied(value, constraint, requirement=None):
    """Does one code meet its constraint?"""
    req = CONSTRAINT_VALUE[constraint] if requirement is None else requirement
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if TARGET[constraint][1] == "floor":
        return bool(value >= req)
    return bool(value <= req)


def groups_present(payload, attribute, garr):
    """Display-ordered groups that were fitted AND appear in the data."""
    fitted = payload.get("group_names") if payload else None
    present = set(pd.unique(garr))
    if fitted:
        ordered = [g for g in GROUP_ORDER[attribute] if g in fitted] + \
                  [g for g in fitted if g not in GROUP_ORDER[attribute]]
    else:
        ordered = list(GROUP_ORDER[attribute])
    return [g for g in ordered if g in present]


# ---- patient-clustered bootstrap ------------------------------------------------------

def patient_index(subjects, seed, n_boot):
    """Yields n_boot resampled row-index arrays, drawing PATIENTS with replacement and
    keeping all of a sampled patient's admissions. Matches
    bootstrap_confidence_intervals_patient.py."""
    uniq = np.unique(subjects)
    idx_of = {p: np.where(subjects == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        yield np.concatenate([idx_of[p] for p in sampled])


def pctl_ci(samples):
    a = np.asarray(samples, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return [None, None]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def fnum(x, p=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{p}f}"


def tex_ci(point, ci, p=3, signed=False):
    """LaTeX cell: point [lo, hi], with the paper's $-$ minus signs."""
    def s(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "n/a"
        txt = f"{v:+.{p}f}" if signed else f"{v:.{p}f}"
        return txt.replace("-", "$-$").replace("+", "$+$")
    if ci is None or ci[0] is None:
        return s(point)
    return f"{s(point)} [{s(ci[0])}, {s(ci[1])}]"


def clean_nan(o):
    if isinstance(o, dict):
        return {k: clean_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean_nan(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o

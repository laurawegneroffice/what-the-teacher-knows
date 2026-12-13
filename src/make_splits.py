"""Patient-level train/val/test split + multi-label top-50 target encoding.

Splits 70/10/20 by subject_id (so no patient leaks across splits), stratified on
race_group x insurance_group. Since those attributes are per-admission but we
split per-patient, each patient is assigned their most-frequent race/insurance as
the stratification key. Also builds the length-50 binary label vector per
admission from the filtered top-50 code list.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from paths import USER_HOME

MIMIC_ROOT = Path(USER_HOME + "/Desktop/MIMIC")
HOSP = MIMIC_ROOT / "mimic-iv-3.1" / "hosp"

REPO = Path(__file__).resolve().parent.parent
COHORT_IN = REPO / "data" / "processed" / "cohort_final.parquet"
COHORT_OUT = REPO / "data" / "processed" / "cohort_split.parquet"
CODES_TOP50 = REPO / "data" / "codes_top50.json"
OUT_SUMMARY = REPO / "results" / "split_summary.txt"

SEED = 42


def mode_first(s):
    # Most common value for the patient; first one wins ties
    m = s.mode()
    return m.iloc[0] if len(m) else s.iloc[0]


def main():
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)

    cohort = pd.read_parquet(COHORT_IN)

    # One stratification key per patient from their dominant race x insurance
    per_patient = cohort.groupby("subject_id").agg(
        race=("race_group", mode_first),
        ins=("insurance_group", mode_first),
    )
    per_patient["strat"] = per_patient["race"] + "|" + per_patient["ins"]

    subjects = per_patient.index.to_numpy()
    strat = per_patient["strat"].to_numpy()

    # 70/30, then split the 30 into 10 val / 20 test (val = 1/3 of the temp block)
    train_subj, temp_subj, _, temp_strat = train_test_split(
        subjects, strat, test_size=0.30, random_state=SEED, stratify=strat
    )
    val_subj, test_subj = train_test_split(
        temp_subj, test_size=2.0 / 3.0, random_state=SEED, stratify=temp_strat
    )

    split_of = {}
    for s in train_subj:
        split_of[s] = "train"
    for s in val_subj:
        split_of[s] = "val"
    for s in test_subj:
        split_of[s] = "test"
    cohort["split"] = cohort["subject_id"].map(split_of)

    # Build the top-50 label vectors from the filtered code list (file order = rank)
    codes50 = json.load(open(CODES_TOP50))
    code_list = [c["icd_code"] for c in codes50]
    title_list = [c["long_title"] for c in codes50]
    code_to_idx = {c: i for i, c in enumerate(code_list)}
    code_set = set(code_list)

    dx = pd.read_csv(
        HOSP / "diagnoses_icd.csv.gz",
        usecols=["hadm_id", "icd_code", "icd_version"],
        low_memory=False,
    )
    dx10_top = dx[
        (dx["icd_version"] == 10)
        & (dx["hadm_id"].isin(set(cohort["hadm_id"])))
        & (dx["icd_code"].isin(code_set))
    ]
    hadm_codes = dx10_top.groupby("hadm_id")["icd_code"].apply(set).to_dict()

    def make_vec(hadm):
        v = [0] * len(code_list)
        for c in hadm_codes.get(hadm, ()):
            v[code_to_idx[c]] = 1
        return v

    cohort["label_vector"] = cohort["hadm_id"].map(make_vec)
    cohort["n_top50"] = cohort["label_vector"].map(sum)

    out = open(OUT_SUMMARY, "w")

    def log(*parts):
        out.write(" ".join(str(p) for p in parts) + "\n")

    log("=" * 70)
    log("SPLIT SIZES (seed =", SEED, ")")
    log("=" * 70)
    for sp in ["train", "val", "test"]:
        sub = cohort[cohort["split"] == sp]
        log(
            f"{sp:5s}  admissions: {len(sub):7d}  ({100*len(sub)/len(cohort):5.2f}%)"
            f"   patients: {sub['subject_id'].nunique():7d}"
        )
    log(f"{'TOTAL':5s}  admissions: {len(cohort):7d}            patients: {cohort['subject_id'].nunique():7d}")

    # Step 2: distributions per split to eyeball stratification
    log("")
    log("=" * 70)
    log("DISTRIBUTIONS PER SPLIT (value_counts normalize=True)")
    log("=" * 70)
    for col in ["race_group", "insurance_group", "age_bin", "gender"]:
        log("")
        log(f"--- {col} ---")
        tbl = pd.DataFrame(
            {
                sp: cohort[cohort["split"] == sp][col].value_counts(normalize=True)
                for sp in ["train", "val", "test"]
            }
        ).round(4)
        log(tbl.to_string())

    # Step 3: per-split label coverage
    log("")
    log("=" * 70)
    log("LABEL COVERAGE PER SPLIT (top-50 filtered codes)")
    log("=" * 70)
    cov = cohort.groupby("split").agg(
        mean_top50_codes_per_adm=("n_top50", "mean"),
        pct_adm_with_ge1=("n_top50", lambda s: 100 * (s > 0).mean()),
    ).round(3)
    log(cov.reindex(["train", "val", "test"]).to_string())

    # Step 4: verify no patient overlap across splits
    log("")
    log("=" * 70)
    log("PATIENT NON-OVERLAP CHECK")
    log("=" * 70)
    sets = {sp: set(cohort[cohort["split"] == sp]["subject_id"]) for sp in ["train", "val", "test"]}
    tv = sets["train"] & sets["val"]
    tt = sets["train"] & sets["test"]
    vt = sets["val"] & sets["test"]
    log("train ∩ val :", len(tv))
    log("train ∩ test:", len(tt))
    log("val ∩ test  :", len(vt))
    log("CONFIRMED: no patient appears in more than one split" if not (tv or tt or vt)
        else "WARNING: patient overlap detected!")

    # Sanity-check encoding on 3 random admissions
    log("")
    log("=" * 70)
    log("3 RANDOM LABEL-ENCODING EXAMPLES")
    log("=" * 70)
    examples = cohort.sample(3, random_state=SEED)
    for _, row in examples.iterrows():
        vec = row["label_vector"]
        positions = [i for i, b in enumerate(vec) if b]
        log("")
        log(f"hadm_id: {row['hadm_id']}  (split={row['split']})")
        log(f"  positions set to 1: {positions}")
        log(f"  n codes: {len(positions)}")
        for i in positions:
            log(f"    [{i:2d}] {code_list[i]:8s} {title_list[i]}")

    out.close()

    # label_vector stays a list column; n_top50 is a helper we can keep too
    cohort.to_parquet(COHORT_OUT, index=False)

    print(f"Wrote split cohort ({len(cohort)} admissions) to {COHORT_OUT}", file=sys.stderr)
    print(f"Wrote summary to {OUT_SUMMARY}", file=sys.stderr)


if __name__ == "__main__":
    main()
    main()

"""Build the analysis cohort: admissions that have both a discharge summary and
at least one ICD-10 code, with patient demographics attached.

One row per admission. No ICD codes attached here yet, just the cohort + the
demographic columns we'll use for the fairness analysis. Distributions are left
raw (unbinned) on purpose so we can eyeball them before deciding on bins.
"""

import sys
from pathlib import Path

import pandas as pd
from paths import USER_HOME

MIMIC_ROOT = Path(USER_HOME + "/Desktop/MIMIC")
HOSP = MIMIC_ROOT / "mimic-iv-3.1" / "hosp"
NOTE = MIMIC_ROOT / "mimic-iv-note-deidentified-free-text-clinical-notes-2" / "note"

REPO = Path(__file__).resolve().parent.parent
OUT_PARQUET = REPO / "data" / "processed" / "cohort_filtered.parquet"
OUT_SUMMARY = REPO / "results" / "cohort_filtering_summary.txt"

DEMOGRAPHIC_COLS = ["race", "insurance", "gender", "marital_status", "language"]

FINAL_COLS = [
    "hadm_id",
    "subject_id",
    "age_at_admission",
    "gender",
    "race",
    "insurance",
    "language",
    "marital_status",
    "admittime",
    "dischtime",
    "hospital_expire_flag",
]


def main():
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)

    out = open(OUT_SUMMARY, "w")

    def log(*parts):
        out.write(" ".join(str(p) for p in parts) + "\n")

    # Loading admissions with the timestamps parsed so we can pull admittime.year later
    admissions = pd.read_csv(
        HOSP / "admissions.csv.gz",
        parse_dates=["admittime", "dischtime"],
        low_memory=False,
    )
    patients = pd.read_csv(HOSP / "patients.csv.gz", low_memory=False)

    # We only need hadm_id from discharge to know which admissions have a summary.
    # Deduping first so multiple notes/addenda per admission don't explode the join.
    discharge = pd.read_csv(NOTE / "discharge.csv.gz", usecols=["hadm_id"], low_memory=False)
    discharge_hadm = discharge.drop_duplicates()

    log("=" * 70)
    log("BEFORE FILTERING")
    log("=" * 70)
    log("admissions rows:", len(admissions))
    log("unique admissions (hadm_id):", admissions["hadm_id"].nunique())
    log("unique patients (subject_id):", admissions["subject_id"].nunique())
    log("admissions with a discharge summary:", discharge_hadm["hadm_id"].nunique())

    # Step 2: keep only admissions that have a discharge summary
    cohort = admissions.merge(discharge_hadm, on="hadm_id", how="inner")

    # Step 3: attach gender + anchor info from patients
    cohort = cohort.merge(
        patients[["subject_id", "gender", "anchor_age", "anchor_year"]],
        on="subject_id",
        how="inner",
    )

    # Step 4: age at admission = anchor_age shifted by the gap between admit year and anchor year
    cohort["age_at_admission"] = cohort["anchor_age"] + (
        cohort["admittime"].dt.year - cohort["anchor_year"]
    )

    log("")
    log("After joining discharge + patients:")
    log("  admissions:", cohort["hadm_id"].nunique())
    log("  patients:", cohort["subject_id"].nunique())

    # Step 5: ICD-10 codes only, then collapse to the set of admissions that have one
    dx = pd.read_csv(
        HOSP / "diagnoses_icd.csv.gz",
        usecols=["hadm_id", "icd_version"],
        low_memory=False,
    )
    dx10 = dx[dx["icd_version"] == 10]
    hadm_with_icd10 = dx10["hadm_id"].drop_duplicates()

    log("")
    log("ICD-10 filtering:")
    log("  total diagnosis rows:", len(dx))
    log("  ICD-10 diagnosis rows:", len(dx10))
    log("  admissions with >=1 ICD-10 code:", len(hadm_with_icd10))

    # Step 6: keep only admissions that have BOTH a note (already true) AND an ICD-10 code
    cohort = cohort.merge(hadm_with_icd10, on="hadm_id", how="inner")

    log("")
    log("=" * 70)
    log("AFTER FILTERING (discharge note AND >=1 ICD-10 code)")
    log("=" * 70)
    log("admissions:", cohort["hadm_id"].nunique())
    log("patients:", cohort["subject_id"].nunique())

    # Sanity check: we expect exactly one row per admission at this point
    log("rows == unique hadm_id:", len(cohort) == cohort["hadm_id"].nunique())

    log("")
    log("=" * 70)
    log("RAW DEMOGRAPHIC DISTRIBUTIONS (unbinned)")
    log("=" * 70)
    for col in DEMOGRAPHIC_COLS:
        log("")
        log(f"--- {col} ---")
        log(cohort[col].value_counts(dropna=False).to_string())

    log("")
    log("=" * 70)
    log("age_at_admission.describe()")
    log("=" * 70)
    log(cohort["age_at_admission"].describe().to_string())

    out.close()

    cohort[FINAL_COLS].to_parquet(OUT_PARQUET, index=False)

    print(f"Wrote cohort ({len(cohort)} admissions) to {OUT_PARQUET}", file=sys.stderr)
    print(f"Wrote summary to {OUT_SUMMARY}", file=sys.stderr)


if __name__ == "__main__":
    main()
    main()

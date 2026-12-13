"""Final ICD-10 code selection: active disease/injury diagnoses only.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd
from paths import USER_HOME

MIMIC_ROOT = Path(USER_HOME + "/Desktop/MIMIC")
HOSP = MIMIC_ROOT / "mimic-iv-3.1" / "hosp"

REPO = Path(__file__).resolve().parent.parent
COHORT_IN = REPO / "data" / "processed" / "cohort_binned.parquet"
COHORT_OUT = REPO / "data" / "processed" / "cohort_final.parquet"
FREQ_CSV = REPO / "results" / "icd10_frequencies_filtered.csv"
OUT_SUMMARY = REPO / "results" / "icd10_selection_summary_filtered.txt"
CODES_DIR = REPO / "data"

COVERAGE_KS = [10, 25, 50, 100, 200]
CANDIDATE_KS = [25, 50, 100]

CM_DIAGNOSIS = re.compile(r"^[A-Z][0-9]")
# The chapters we drop, keyed by leading letter
DROP_LETTERS = {"V", "W", "X", "Y", "Z"}


def exclusion_reason(code):
    # Returns why a code is dropped, or None if it's a Chapter 1-19 diagnosis we keep
    first = code[0]
    if first in DROP_LETTERS:
        return first  # external-cause (V/W/X/Y) or factor (Z) chapter
    if not CM_DIAGNOSIS.match(code):
        # leftover U special-purpose codes or any non-CM/PCS formatting
        return "U_or_non_CM"
    return None


def main():
    FREQ_CSV.parent.mkdir(parents=True, exist_ok=True)
    CODES_DIR.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)

    cohort = pd.read_parquet(COHORT_IN)
    cohort_hadm = set(cohort["hadm_id"])
    n_cohort = cohort["hadm_id"].nunique()

    dx = pd.read_csv(
        HOSP / "diagnoses_icd.csv.gz",
        usecols=["hadm_id", "icd_code", "icd_version"],
        low_memory=False,
    )
    dx10 = dx[(dx["icd_version"] == 10) & (dx["hadm_id"].isin(cohort_hadm))]

    pairs = dx10[["hadm_id", "icd_code"]].drop_duplicates()
    pairs = pairs.assign(reason=pairs["icd_code"].map(exclusion_reason))
    kept = pairs[pairs["reason"].isna()]
    dropped = pairs[pairs["reason"].notna()]

    desc = pd.read_csv(HOSP / "d_icd_diagnoses.csv.gz", low_memory=False)
    desc10 = desc[desc["icd_version"] == 10][["icd_code", "long_title"]]

    # Admissions surviving the filter become the final cohort
    kept_hadm = set(kept["hadm_id"])
    n_final = len(kept_hadm)
    # Coverage/frequency percentages are over the final modeling cohort
    n_adm = n_final

    out = open(OUT_SUMMARY, "w")

    def log(*parts):
        out.write(" ".join(str(p) for p in parts) + "\n")

    chapter_names = {
        "V": "V - external causes (transport accidents)",
        "W": "W - external causes (other accidental injury)",
        "X": "X - external causes (other)",
        "Y": "Y - external causes (complications of care, place, supplementary)",
        "Z": "Z - factors influencing health status",
        "U_or_non_CM": "U special-purpose / non-CM formatting",
    }

    log("=" * 70)
    log("FINAL FILTER: keep Chapters 1-19 (A-T), drop Chapters 20-21 (V/W/X/Y/Z)")
    log("=" * 70)
    log("diagnosis assignments (admission-code pairs):")
    log("  before:", len(pairs))
    log("  after :", len(kept))
    log("  dropped:", len(dropped))
    log("")
    log("distinct codes:")
    log("  before:", pairs["icd_code"].nunique())
    log("  after :", kept["icd_code"].nunique())
    log("  dropped:", dropped["icd_code"].nunique())
    log("")
    log("admissions:")
    log("  in cohort:", n_cohort)
    log("  with >=1 code after filter:", n_final)
    log("  losing ALL their codes:", n_cohort - n_final)
    log("")

    # Step 2: per-chapter drop breakdown
    by_reason_assign = dropped["reason"].value_counts()
    by_reason_codes = dropped.drop_duplicates("icd_code")["reason"].value_counts()
    log("dropped by chapter  (assignments | distinct codes):")
    for r in ["Z", "V", "W", "X", "Y", "U_or_non_CM"]:
        a = int(by_reason_assign.get(r, 0))
        c = int(by_reason_codes.get(r, 0))
        if a or c:
            log(f"  {chapter_names[r]:65s}  {a:>8d} | {c:>5d}")

    # Step 3: recompute frequencies + coverage on the kept set
    freq = (
        kept.groupby("icd_code")
        .size()
        .reset_index(name="admission_count")
        .merge(desc10, on="icd_code", how="left")
        .sort_values("admission_count", ascending=False)
        .reset_index(drop=True)
    )
    freq["percent_of_admissions"] = 100 * freq["admission_count"] / n_adm
    freq = freq[["icd_code", "long_title", "admission_count", "percent_of_admissions"]]
    freq.to_csv(FREQ_CSV, index=False)

    log("")
    log("=" * 70)
    log("TOP 100 DISEASE/INJURY ICD-10 CODES (Chapters 1-19)")
    log("=" * 70)
    top100 = freq.head(100).copy()
    top100["percent_of_admissions"] = top100["percent_of_admissions"].round(2)
    log(top100.to_string(index=True))

    total_mass = freq["admission_count"].sum()
    log("")
    log("=" * 70)
    log("COVERAGE BY TOP-K (final filtered set, denominator = final cohort)")
    log("=" * 70)
    rows = []
    for k in COVERAGE_KS:
        topk_codes = set(freq.head(k)["icd_code"])
        in_topk = kept[kept["icd_code"].isin(topk_codes)]
        rows.append(
            {
                "top_k": k,
                "pct_admissions_with_>=1": round(100 * in_topk["hadm_id"].nunique() / n_adm, 2),
                "mean_topk_codes_per_adm": round(len(in_topk) / n_adm, 2),
                "pct_code_mass": round(100 * freq.head(k)["admission_count"].sum() / total_mass, 2),
            }
        )
    log(pd.DataFrame(rows).to_string(index=False))

    # Step 5: finalize the cohort (drop zero-code admissions), preserving binning
    log("")
    log("=" * 70)
    log("COHORT FINALIZATION")
    log("=" * 70)
    final_cohort = cohort[cohort["hadm_id"].isin(kept_hadm)].copy()
    log("cohort admissions before:", n_cohort)
    log("cohort admissions after :", final_cohort["hadm_id"].nunique())
    log("dropped (zero codes)    :", n_cohort - final_cohort["hadm_id"].nunique())

    out.close()

    # Step 4: overwrite candidate lists with the chapter-restricted sets
    for k in CANDIDATE_KS:
        records = freq.head(k)[["icd_code", "long_title"]].to_dict(orient="records")
        with open(CODES_DIR / f"codes_top{k}.json", "w") as f:
            json.dump(records, f, indent=2)

    final_cohort.to_parquet(COHORT_OUT, index=False)

    print(f"Wrote filtered frequency table ({len(freq)} codes) to {FREQ_CSV}", file=sys.stderr)
    print(f"Wrote summary to {OUT_SUMMARY}", file=sys.stderr)
    print(f"Overwrote codes_top{{25,50,100}}.json with chapter-restricted sets", file=sys.stderr)
    print(f"Wrote final cohort ({len(final_cohort)} admissions) to {COHORT_OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
    main()

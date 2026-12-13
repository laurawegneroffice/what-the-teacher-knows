"""Bin the cohort demographics into the groups we'll actually slice on.
"""

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
IN_PARQUET = REPO / "data" / "processed" / "cohort_filtered.parquet"
OUT_PARQUET = REPO / "data" / "processed" / "cohort_binned.parquet"
OUT_SUMMARY = REPO / "results" / "cohort_binning_summary.txt"


def bin_race(race):
    # NaN guard, though race has no missing values in this cohort
    if not isinstance(race, str):
        return "Unknown"
    if race.startswith("WHITE"):
        return "White"
    if race.startswith("BLACK"):
        return "Black"
    if "HISPANIC" in race:
        return "Hispanic"
    if race.startswith("ASIAN"):
        return "Asian"
    if race in ("UNKNOWN", "PATIENT DECLINED TO ANSWER", "UNABLE TO OBTAIN"):
        return "Unknown"
    return "Other"


def bin_insurance(ins):
    # Everything that isn't one of the three main payers (incl. NaN) becomes Other
    if ins in ("Medicare", "Medicaid", "Private"):
        return ins
    return "Other"


def bin_age(age):
    if age < 40:
        return "18-39"
    if age < 65:
        return "40-64"
    if age < 80:
        return "65-79"
    return "80+"


def bin_language(lang):
    if lang == "English":
        return "English"
    if not isinstance(lang, str):
        return "Unknown"
    return "Non-English"


def main():
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)

    cohort = pd.read_parquet(IN_PARQUET)

    cohort["race_group"] = cohort["race"].map(bin_race)
    cohort["insurance_group"] = cohort["insurance"].map(bin_insurance)
    cohort["age_bin"] = cohort["age_at_admission"].map(bin_age)
    cohort["language_group"] = cohort["language"].map(bin_language)

    # Fixed orderings so the value_counts / cross-tabs read consistently
    race_order = ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"]
    insurance_order = ["Medicare", "Medicaid", "Private", "Other"]
    age_order = ["18-39", "40-64", "65-79", "80+"]
    language_order = ["English", "Non-English", "Unknown"]

    out = open(OUT_SUMMARY, "w")

    def log(*parts):
        out.write(" ".join(str(p) for p in parts) + "\n")

    def section(title):
        log("")
        log("=" * 70)
        log(title)
        log("=" * 70)

    section("BINNED VALUE COUNTS")
    for col, order in [
        ("race_group", race_order),
        ("insurance_group", insurance_order),
        ("age_bin", age_order),
        ("language_group", language_order),
    ]:
        log("")
        log(f"--- {col} ---")
        log(cohort[col].value_counts().reindex(order).to_string())

    def crosstab(a, a_order, b, b_order):
        ct = pd.crosstab(cohort[a], cohort[b])
        return ct.reindex(index=a_order, columns=b_order)

    section("CROSSTAB: race_group x insurance_group")
    log(crosstab("race_group", race_order, "insurance_group", insurance_order).to_string())

    section("CROSSTAB: race_group x age_bin")
    log(crosstab("race_group", race_order, "age_bin", age_order).to_string())

    section("CROSSTAB: insurance_group x age_bin")
    log(crosstab("insurance_group", insurance_order, "age_bin", age_order).to_string())

    section("CROSSTAB: race_group x gender")
    log(crosstab("race_group", race_order, "gender", ["F", "M"]).to_string())

    out.close()

    cohort.to_parquet(OUT_PARQUET, index=False)

    print(f"Wrote binned cohort ({len(cohort)} admissions) to {OUT_PARQUET}", file=sys.stderr)
    print(f"Wrote summary to {OUT_SUMMARY}", file=sys.stderr)


if __name__ == "__main__":
    main()

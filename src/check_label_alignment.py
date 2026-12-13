"""Sanity check: is label_vector[i] really codes_top50.json[i]?
"""

import json
import sys
from pathlib import Path

import pandas as pd
from paths import DATA_ROOT, USER_HOME

REPO = Path(__file__).resolve().parent.parent
CODES = REPO / "data" / "codes_top50.json"
COHORT = REPO / "data" / "processed" / "cohort_split.parquet"
OUT = REPO / "results" / "label_alignment_check.json"
N_SAMPLE = 100
SEED = 42

# diagnoses_icd lives with the MIMIC hosp module; try the GPU cluster then the local Mac copy
DIAG_CANDIDATES = [
    DATA_ROOT + "/mimic_hosp/diagnoses_icd.csv.gz",
    DATA_ROOT + "/mimic-iv-3.1/hosp/diagnoses_icd.csv.gz",
    USER_HOME + "/Desktop/MIMIC/mimic-iv-3.1/hosp/diagnoses_icd.csv.gz",
]


def first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def main():
    codes = [c["icd_code"] for c in json.load(open(CODES))]
    cohort = pd.read_parquet(COHORT, columns=["hadm_id", "label_vector"])

    diag = first_existing(DIAG_CANDIDATES)
    if diag is None:
        sys.exit(f"ERROR: diagnoses_icd.csv.gz not found in {DIAG_CANDIDATES}")

    sample = cohort.sample(N_SAMPLE, random_state=SEED).reset_index(drop=True)
    hadm_set = set(int(h) for h in sample["hadm_id"])

    dx = pd.read_csv(diag, usecols=["hadm_id", "icd_code", "icd_version"], low_memory=False)
    dx10 = dx[(dx["icd_version"] == 10) & (dx["hadm_id"].isin(hadm_set))]
    raw_codes = dx10.groupby("hadm_id")["icd_code"].apply(set).to_dict()

    mismatches, checked = [], 0
    for row in sample.itertuples():
        h = int(row.hadm_id)
        lv = list(row.label_vector)
        present = raw_codes.get(h, set())
        for i, c in enumerate(codes):
            expected = 1 if c in present else 0
            actual = int(lv[i])
            checked += 1
            if expected != actual:
                mismatches.append({"hadm_id": h, "code_index": i, "code": c,
                                   "expected": expected, "actual": actual})

    result = {
        "n_admissions": N_SAMPLE, "n_codes": len(codes), "n_checks": checked,
        "n_mismatch": len(mismatches), "verdict": "PASS" if not mismatches else "FAIL",
        "source": str(diag), "seed": SEED,
        "mismatches": mismatches[:100],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))

    print(f"Checked {checked:,} (admission × code) cells over {N_SAMPLE} admissions")
    print(f"Source of truth: {diag}")
    print(f"Mismatches: {len(mismatches)}")
    print(f"VERDICT: {result['verdict']}")
    for m in mismatches[:10]:
        print(f"  MISMATCH hadm={m['hadm_id']} idx={m['code_index']} code={m['code']} "
              f"expected={m['expected']} actual={m['actual']}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
    main()

"""Descriptive statistics for the paper methods section.

Reports everything the methods section needs about the cohort, from the processed cohort
parquet + the top-50 code list (and, for the filter chain and note lengths, the raw MIMIC
tables). Writes a structured JSON and a human-readable markdown with copy-paste-ready
numbers and tables.

Sections:
  1. Filter chain: raw MIMIC -> 122,235, with counts at each step.
  2. Discharge-summary token-length distribution (Qwen2.5 tokenizer, same as extraction).
  3. Top-50 ICD code list with chapter, per-split prevalence, and codes-per-admission.
  4. Demographic breakdowns per split (to show stratification balance).
  5. Race x insurance cross-tab (the joint distribution stratification was based on).

Raw MIMIC + note text are read locally for aggregate counts/lengths only -- no patient text
is printed or written anywhere. Sections 1-2 degrade gracefully (recorded note in the
output) if the raw MIMIC tables / tokenizer aren't reachable, so the parquet-only sections
(3-5) always run.
"""

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from paths import DATA_ROOT, USER_HOME

REPO = Path(__file__).resolve().parent.parent
MIMIC_ROOT = Path(USER_HOME + "/Desktop/MIMIC")
HOSP = MIMIC_ROOT / "mimic-iv-3.1" / "hosp"
# Note dir differs by host (Mac MIMIC vs the GPU cluster /data); pick whichever has discharge.csv.gz
NOTE_CANDIDATES = [MIMIC_ROOT / "mimic-iv-note-deidentified-free-text-clinical-notes-2" / "note",
                   Path(DATA_ROOT + "/mimic_notes")]
NOTE = next((p for p in NOTE_CANDIDATES if (p / "discharge.csv.gz").exists()), NOTE_CANDIDATES[0])

COHORT = REPO / "data" / "processed" / "cohort_split.parquet"
COHORT_FILTERED = REPO / "data" / "processed" / "cohort_filtered.parquet"
CODES = REPO / "data" / "codes_top50.json"
OUT_JSON = REPO / "results" / "cohort_descriptive_stats.json"
OUT_MD = REPO / "results" / "cohort_descriptive_stats.md"

TOKENIZER_ID = "Qwen/Qwen2.5-32B-Instruct"
TRUNC_CAP = 3000

SPLITS = ["train", "val", "test"]
RACE_ORDER = ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"]
INS_ORDER = ["Medicare", "Medicaid", "Private", "Other"]
AGE_ORDER = ["18-39", "40-64", "65-79", "80+"]
GENDER_ORDER = ["F", "M"]
LANG_ORDER = ["English", "Non-English", "Unknown"]
DEMO_COLS = [("race_group", RACE_ORDER), ("insurance_group", INS_ORDER),
             ("age_bin", AGE_ORDER), ("gender", GENDER_ORDER), ("language_group", LANG_ORDER)]


# ICD-10-CM chapters (A00-T88 only; we dropped U onward). Keyed by (first letter, num range).
def icd_chapter(code):
    L, num = code[0], int(code[1:3]) if code[1:3].isdigit() else 0
    table = [
        ("A", 0, 99, "I", "Certain infectious and parasitic diseases"),
        ("B", 0, 99, "I", "Certain infectious and parasitic diseases"),
        ("C", 0, 99, "II", "Neoplasms"),
        ("D", 0, 49, "II", "Neoplasms"),
        ("D", 50, 99, "III", "Diseases of the blood and immune mechanism"),
        ("E", 0, 99, "IV", "Endocrine, nutritional and metabolic diseases"),
        ("F", 0, 99, "V", "Mental, behavioural and neurodevelopmental disorders"),
        ("G", 0, 99, "VI", "Diseases of the nervous system"),
        ("H", 0, 59, "VII", "Diseases of the eye and adnexa"),
        ("H", 60, 95, "VIII", "Diseases of the ear and mastoid process"),
        ("I", 0, 99, "IX", "Diseases of the circulatory system"),
        ("J", 0, 99, "X", "Diseases of the respiratory system"),
        ("K", 0, 99, "XI", "Diseases of the digestive system"),
        ("L", 0, 99, "XII", "Diseases of the skin and subcutaneous tissue"),
        ("M", 0, 99, "XIII", "Diseases of the musculoskeletal system"),
        ("N", 0, 99, "XIV", "Diseases of the genitourinary system"),
        ("O", 0, 99, "XV", "Pregnancy, childbirth and the puerperium"),
        ("P", 0, 99, "XVI", "Certain conditions originating in the perinatal period"),
        ("Q", 0, 99, "XVII", "Congenital malformations and chromosomal abnormalities"),
        ("R", 0, 99, "XVIII", "Symptoms, signs and abnormal clinical findings"),
        ("S", 0, 99, "XIX", "Injury, poisoning and external causes"),
        ("T", 0, 99, "XIX", "Injury, poisoning and external causes"),
    ]
    for letter, lo, hi, roman, name in table:
        if L == letter and lo <= num <= hi:
            return roman, name
    return "?", "Unknown chapter"


def ordered_groups(series, order):
    present = [g for g in order if (series == g).any()]
    extra = [g for g in series.dropna().unique() if g not in order]
    return present + list(extra)


# ---- section 1: filter chain ----

def filter_chain(cohort, cohort_filtered):
    # Counts recorded from the original Mac run (build_cohort.py + select_codes_filtered.py),
    # used as fallbacks when the raw MIMIC tables / intermediate parquets aren't on this host
    # (e.g. on the GPU cluster, where only cohort_split.parquet exists).
    MAC = {"raw_admissions": 546028, "admissions_with_discharge_summary": 331793,
           "after_discharge_and_icd10": 122288}

    n_final = int(cohort["hadm_id"].nunique())   # cohort_split is everywhere -> always live
    chain, notes = {}, []

    # Pre-filter counts: live from raw MIMIC if reachable here, else the recorded Mac numbers
    try:
        adm = pd.read_csv(HOSP / "admissions.csv.gz", usecols=["hadm_id", "subject_id"],
                          low_memory=False)
        disch = pd.read_csv(NOTE / "discharge.csv.gz", usecols=["hadm_id"], low_memory=False)
        dx = pd.read_csv(HOSP / "diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_version"],
                         low_memory=False)
        chain.update({
            "raw_admissions": int(adm["hadm_id"].nunique()),
            "raw_patients": int(adm["subject_id"].nunique()),
            "admissions_with_discharge_summary": int(disch["hadm_id"].nunique()),
            "admissions_with_icd10_any": int(dx[dx["icd_version"] == 10]["hadm_id"].nunique()),
        })
        notes.append("pre-filter counts recomputed from raw MIMIC-IV")
    except (FileNotFoundError, OSError):
        chain.update({"raw_admissions": MAC["raw_admissions"],
                      "admissions_with_discharge_summary": MAC["admissions_with_discharge_summary"]})
        notes.append("pre-filter counts from the original Mac run (raw MIMIC not on this host)")

    # discharge+ICD-10 count: live from cohort_filtered if present, else the recorded Mac number
    if cohort_filtered is not None:
        n_both = int(cohort_filtered["hadm_id"].nunique())
        notes.append("discharge+ICD-10 count from cohort_filtered.parquet")
    else:
        n_both = MAC["after_discharge_and_icd10"]
        notes.append("discharge+ICD-10 count from the original Mac run (cohort_filtered.parquet absent)")

    chain.update({
        "after_discharge_and_icd10": n_both,
        "after_chapter_A_T_filter": n_final,           # cohort_final/split, always live
        "dropped_no_A_T_diagnosis": int(n_both - n_final),
        "final_cohort": n_final,
        "source": "; ".join(notes) + f"; final cohort live from {COHORT.name}",
        "definitions": {
            "after_discharge_and_icd10": "admissions with BOTH a discharge summary AND >=1 "
                "ICD-10 diagnosis (this also drops ICD-9-era admissions, which carry no ICD-10 codes)",
            "after_chapter_A_T_filter": "admissions retaining >=1 ICD-10-CM diagnosis in chapters "
                "I-XIX (A00-T88); admissions whose codes were all chapter 20-21 (V/W/X/Y external "
                "causes, Z factors) or U special codes are dropped",
        },
    })
    return chain


# ---- section 2: note token lengths ----

def note_token_lengths(cohort):
    cohort_hadm = set(int(h) for h in cohort["hadm_id"])
    out = {"tokenizer": TOKENIZER_ID, "truncation_cap": TRUNC_CAP}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, trust_remote_code=True)
        notes = pd.read_csv(NOTE / "discharge.csv.gz", usecols=["hadm_id", "note_seq", "text"],
                            low_memory=False)
        notes = notes[notes["hadm_id"].isin(cohort_hadm)].sort_values(["hadm_id", "note_seq"])
        # First note per admission, matching the extraction pipeline
        texts = notes.groupby("hadm_id")["text"].first().tolist()
        # Chunked tokenization; keep only the lengths (no text retained, no text printed)
        lengths = []
        for i in range(0, len(texts), 1000):
            enc = tok(texts[i:i + 1000], add_special_tokens=False)["input_ids"]
            lengths.extend(len(x) for x in enc)
        a = np.array(lengths)
        pct = lambda p: float(np.percentile(a, p))
        out.update({
            "n_notes": int(len(a)),
            "mean": float(a.mean()), "median": float(np.median(a)),
            "min": int(a.min()), "max": int(a.max()),
            "percentiles": {str(p): pct(p) for p in (5, 25, 50, 75, 95, 99)},
            "pct_over_cap": float(100 * (a > TRUNC_CAP).mean()),
        })
    except Exception as e:
        out["error"] = f"not computed ({type(e).__name__}: {e})"
        print(f"note_token_lengths skipped: {e}", file=sys.stderr)
    return out


# ---- section 3: codes ----

def code_stats(cohort, codes):
    code_list = [c["icd_code"] for c in codes]
    Y = {sp: np.array(cohort[cohort["split"] == sp]["label_vector"].tolist(), dtype=np.int8)
         for sp in SPLITS}
    Yall = np.array(cohort["label_vector"].tolist(), dtype=np.int8)

    rows = []
    for j, c in enumerate(codes):
        roman, chap = icd_chapter(c["icd_code"])
        row = {"rank": j + 1, "icd_code": c["icd_code"], "description": c["long_title"],
               "chapter": f"{roman}. {chap}",
               "prevalence_overall": float(Yall[:, j].mean()),
               "n_pos_overall": int(Yall[:, j].sum())}
        for sp in SPLITS:
            row[f"prevalence_{sp}"] = float(Y[sp][:, j].mean())
            row[f"n_pos_{sp}"] = int(Y[sp][:, j].sum())
        rows.append(row)

    cpa = cohort["n_top50"].to_numpy()
    cpa_by_split = {sp: float(cohort[cohort["split"] == sp]["n_top50"].mean()) for sp in SPLITS}
    codes_per_adm = {
        "note": "counts only top-50 codes per admission (label_vector.sum())",
        "mean": float(cpa.mean()), "median": float(np.median(cpa)),
        "p5": float(np.percentile(cpa, 5)), "p25": float(np.percentile(cpa, 25)),
        "p75": float(np.percentile(cpa, 75)), "p95": float(np.percentile(cpa, 95)),
        "min": int(cpa.min()), "max": int(cpa.max()), "mean_by_split": cpa_by_split,
    }
    return {"n_codes": len(code_list), "codes": rows, "codes_per_admission": codes_per_adm}


# ---- section 4: demographics per split ----

def demographics(cohort):
    out = {}
    for col, order in DEMO_COLS:
        groups = ordered_groups(cohort[col], order)
        block = {}
        for sp in ["overall"] + SPLITS:
            sub = cohort if sp == "overall" else cohort[cohort["split"] == sp]
            n = len(sub)
            vc = sub[col].value_counts(dropna=False)
            block[sp] = {str(g): {"n": int(vc.get(g, 0)), "pct": float(100 * vc.get(g, 0) / n)}
                         for g in groups}
        out[col] = block
    return out


# ---- section 5: race x insurance ----

def race_insurance_crosstab(cohort):
    ct = pd.crosstab(cohort["race_group"], cohort["insurance_group"])
    races = [r for r in RACE_ORDER if r in ct.index]
    inss = [i for i in INS_ORDER if i in ct.columns]
    return {str(r): {str(i): int(ct.loc[r, i]) for i in inss} for r in races}


# ---- markdown ----

def pct(x):
    return f"{x:.1f}"


def build_md(stats):
    L = []
    A = L.append
    A("# Cohort descriptive statistics\n")
    A("Generated by `src/cohort_descriptive_stats.py` from `cohort_split.parquet`, "
      "`codes_top50.json`, and the raw MIMIC-IV tables. Numbers are copy-paste ready.\n")

    # 1. filter chain
    fc = stats["filter_chain"]
    A("## 1. Cohort construction (filter chain)\n")
    A(f"_Source: {fc['source']}._\n")
    A("| Step | Admissions |")
    A("|---|---:|")
    A(f"| Raw MIMIC-IV admissions | {fc['raw_admissions']:,} |")
    A(f"| With a discharge summary | {fc['admissions_with_discharge_summary']:,} |")
    if "admissions_with_icd10_any" in fc:
        A(f"| (admissions with any ICD-10 code) | {fc['admissions_with_icd10_any']:,} |")
    A(f"| With discharge summary **and** ≥1 ICD-10 code | {fc['after_discharge_and_icd10']:,} |")
    A(f"| After keeping only chapters I–XIX (A00–T88) | {fc['after_chapter_A_T_filter']:,} |")
    A(f"| **Final cohort** | **{fc['final_cohort']:,}** |")
    A("")
    A(f"The chapter filter drops {fc['dropped_no_A_T_diagnosis']} admissions whose only codes "
      "were chapter 20–21 (V/W/X/Y external causes, Z factors) or U special codes. "
      f"{fc['definitions']['after_discharge_and_icd10']}.\n")

    # 2. note lengths
    nl = stats["note_token_lengths"]
    A("## 2. Discharge-summary length (tokens)\n")
    if "error" in nl:
        A(f"_Not computed: {nl['error']}. Run on a host with the MIMIC note table + tokenizer._\n")
    else:
        p = nl["percentiles"]
        A(f"Token counts use the `{nl['tokenizer']}` tokenizer (the one used for hidden-state "
          f"extraction), first note per admission, n = {nl['n_notes']:,}.\n")
        A("| Statistic | Tokens |")
        A("|---|---:|")
        A(f"| Mean | {nl['mean']:.0f} |")
        A(f"| Median | {nl['median']:.0f} |")
        A(f"| Min | {nl['min']:,} |")
        A(f"| Max | {nl['max']:,} |")
        for q in (5, 25, 50, 75, 95, 99):
            A(f"| {q}th percentile | {p[str(q)]:.0f} |")
        A("")
        A(f"**{nl['pct_over_cap']:.1f}%** of summaries exceed the {nl['truncation_cap']}-token "
          "truncation cap used in extraction.\n")

    # 3. codes
    cs = stats["code_stats"]
    cpa = cs["codes_per_admission"]
    A("## 3. Top-50 ICD-10 codes\n")
    A(f"Mean top-50 codes per admission: **{cpa['mean']:.2f}** (median {cpa['median']:.0f}, "
      f"5th–95th pct {cpa['p5']:.0f}–{cpa['p95']:.0f}, range {cpa['min']}–{cpa['max']}). "
      f"By split: train {cpa['mean_by_split']['train']:.2f}, val "
      f"{cpa['mean_by_split']['val']:.2f}, test {cpa['mean_by_split']['test']:.2f}.\n")
    A("| # | Code | Description | Chapter | Prev. train | Prev. val | Prev. test |")
    A("|---:|---|---|---|---:|---:|---:|")
    for r in cs["codes"]:
        A(f"| {r['rank']} | {r['icd_code']} | {r['description']} | {r['chapter']} | "
          f"{pct(100*r['prevalence_train'])}% | {pct(100*r['prevalence_val'])}% | "
          f"{pct(100*r['prevalence_test'])}% |")
    A("")

    # 4. demographics
    A("## 4. Demographics by split\n")
    A("Per-group counts (and % of split) for train / val / test — confirms the stratified "
      "split kept subgroup proportions balanced.\n")
    nice = {"race_group": "Race", "insurance_group": "Insurance", "age_bin": "Age band",
            "gender": "Gender", "language_group": "Language"}
    for col, _ in DEMO_COLS:
        block = stats["demographics"][col]
        A(f"### {nice[col]}\n")
        A("| Group | Train | Val | Test | Overall |")
        A("|---|---:|---:|---:|---:|")
        for g in block["overall"]:
            cells = []
            for sp in SPLITS + ["overall"]:
                b = block[sp][g]
                cells.append(f"{b['n']:,} ({pct(b['pct'])}%)")
            A(f"| {g} | " + " | ".join(cells) + " |")
        A("")

    # 5. crosstab
    ct = stats["race_insurance_crosstab"]
    A("## 5. Race × insurance (full cohort)\n")
    A("The joint distribution the stratification key was built on.\n")
    inss = [i for i in INS_ORDER if any(i in row for row in ct.values())]
    A("| Race \\\\ Insurance | " + " | ".join(inss) + " | Total |")
    A("|---|" + "---:|" * (len(inss) + 1))
    for race, row in ct.items():
        vals = [row.get(i, 0) for i in inss]
        A(f"| {race} | " + " | ".join(f"{v:,}" for v in vals) + f" | {sum(vals):,} |")
    A("")
    return "\n".join(L)


def main():
    cohort = pd.read_parquet(COHORT)
    # Intermediate only exists on the Mac; on the GPU cluster we fall back to recorded counts
    cohort_filtered = pd.read_parquet(COHORT_FILTERED) if COHORT_FILTERED.exists() else None
    codes = json.load(open(CODES))

    stats = {
        "filter_chain": filter_chain(cohort, cohort_filtered),
        "note_token_lengths": note_token_lengths(cohort),
        "code_stats": code_stats(cohort, codes),
        "demographics": demographics(cohort),
        "race_insurance_crosstab": race_insurance_crosstab(cohort),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(stats, indent=2))
    OUT_MD.write_text(build_md(stats))

    fc = stats["filter_chain"]
    print(f"Final cohort: {fc['final_cohort']:,}  (filter source: {fc['source']})")
    nl = stats["note_token_lengths"]
    if "mean" in nl:
        print(f"Note length: mean {nl['mean']:.0f} tok, {nl['pct_over_cap']:.1f}% over {TRUNC_CAP}")
    print(f"Wrote {OUT_JSON}\n      {OUT_MD}")


if __name__ == "__main__":
    main()
    main()

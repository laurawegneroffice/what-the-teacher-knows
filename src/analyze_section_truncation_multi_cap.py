"""Section truncation analysis: reports statistics at multiple token caps and saves
per-admission offsets for downstream analysis.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from paths import DATA_ROOT

REPO = Path(__file__).resolve().parent.parent
COHORT = REPO / "data" / "processed" / "cohort_split.parquet"
OUT_JSON = REPO / "results" / "section_truncation_multi_cap.json"
OUT_MD = REPO / "results" / "section_truncation_multi_cap.md"
OUT_PARQUET = REPO / "results" / "diagnosis_offsets_per_admission.parquet"
TOKENIZER_ID = "Qwen/Qwen2.5-32B-Instruct"
CAPS = [3000, 4000, 5000, 6000, 8000]

NOTE_CANDIDATES = [
    DATA_ROOT + "/mimic_notes/discharge.csv.gz",
]

DIAGNOSIS_HEADERS = ["Discharge Diagnosis", "Final Diagnosis"]


def first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def make_pattern(header):
    h = re.escape(header).replace("Diagnosis", "Diagnos[ie]s")
    return re.compile(r"(?im)^[ \t]*" + h + r"\b")


def main():
    note_path = first_existing(NOTE_CANDIDATES)
    if note_path is None:
        sys.exit(f"ERROR: discharge.csv.gz not found in {NOTE_CANDIDATES}")

    print(f"Loading tokenizer {TOKENIZER_ID}...", file=sys.stderr)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, trust_remote_code=True)

    print(f"Loading cohort split from {COHORT}...", file=sys.stderr)
    cohort = pd.read_parquet(COHORT)
    cohort_ids = set(int(h) for h in cohort["hadm_id"])
    print(f"Cohort: {len(cohort):,} admissions", file=sys.stderr)

    print(f"Loading notes from {note_path}...", file=sys.stderr)
    notes = pd.read_csv(note_path, usecols=["hadm_id", "note_seq", "text"], low_memory=False)
    notes = notes[notes["hadm_id"].isin(cohort_ids)]
    notes = notes.sort_values(["hadm_id", "note_seq"]).groupby("hadm_id")["text"].first().reset_index()
    print(f"Matched {len(notes):,} cohort notes", file=sys.stderr)

    diag_patterns = [make_pattern(h) for h in DIAGNOSIS_HEADERS]

    records = []
    for i, row in enumerate(notes.itertuples()):
        if i % 5000 == 0:
            print(f"  Processed {i:,}/{len(notes):,}", file=sys.stderr)
        hadm_id = int(row.hadm_id)
        text = row.text

        # Find earliest diagnosis header (character offset)
        earliest_char = None
        for pat in diag_patterns:
            m = pat.search(text)
            if m:
                if earliest_char is None or m.start() < earliest_char:
                    earliest_char = m.start()

        # Get total note token count
        ids = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        total_tokens = len(ids["input_ids"])

        if earliest_char is None:
            # No diagnosis section found
            records.append({
                "hadm_id": hadm_id,
                "n_tokens": total_tokens,
                "has_diag_section": False,
                "diag_start_token": None,
                "split": cohort.loc[cohort["hadm_id"] == hadm_id, "split"].iloc[0] if len(cohort.loc[cohort["hadm_id"] == hadm_id]) else "",
            })
        else:
            # Convert character offset to token offset
            offsets = ids["offset_mapping"]
            diag_start_token = None
            for j, (start_char, end_char) in enumerate(offsets):
                if start_char >= earliest_char:
                    diag_start_token = j
                    break
            if diag_start_token is None:
                diag_start_token = total_tokens  # section header past end (shouldn't happen)
            records.append({
                "hadm_id": hadm_id,
                "n_tokens": total_tokens,
                "has_diag_section": True,
                "diag_start_token": diag_start_token,
                "split": cohort.loc[cohort["hadm_id"] == hadm_id, "split"].iloc[0] if len(cohort.loc[cohort["hadm_id"] == hadm_id]) else "",
            })

    df = pd.DataFrame(records)
    print(f"Saving per-admission offsets to {OUT_PARQUET}...", file=sys.stderr)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)

    # Aggregate stats
    n = len(df)
    n_with_section = int(df["has_diag_section"].sum())
    pct_with_section = 100 * n_with_section / n

    per_cap = {}
    for cap in CAPS:
        # "Lost" = has section but section start > cap
        lost_mask = df["has_diag_section"] & (df["diag_start_token"] > cap)
        # Of all notes (whether they have a section or not)
        pct_of_all_notes_lost = 100 * lost_mask.sum() / n
        # Of notes that have a section
        pct_of_present_lost = 100 * lost_mask.sum() / n_with_section if n_with_section else 0
        # Of long notes (n_tokens > cap) that have a section
        long_notes_with_section = df["has_diag_section"] & (df["n_tokens"] > cap)
        n_long_with_section = int(long_notes_with_section.sum())
        long_with_section_lost = long_notes_with_section & (df["diag_start_token"] > cap)
        pct_of_long_lost = 100 * long_with_section_lost.sum() / n_long_with_section if n_long_with_section else 0
        # Note lengths
        n_over_cap = int((df["n_tokens"] > cap).sum())
        pct_over_cap = 100 * n_over_cap / n
        per_cap[cap] = {
            "cap_tokens": cap,
            "pct_all_notes_lost": pct_of_all_notes_lost,
            "pct_notes_with_section_lost": pct_of_present_lost,
            "pct_long_notes_with_section_lost": pct_of_long_lost,
            "n_all_notes_lost": int(lost_mask.sum()),
            "n_over_cap": n_over_cap,
            "pct_notes_over_cap": pct_over_cap,
        }

    payload = {
        "tokenizer": TOKENIZER_ID,
        "source": str(note_path),
        "n_notes": n,
        "n_with_diagnosis_section": n_with_section,
        "pct_with_diagnosis_section": pct_with_section,
        "per_cap": per_cap,
    }

    print(f"Saving JSON to {OUT_JSON}...", file=sys.stderr)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Markdown
    md_lines = [
        "# Multi-cap discharge summary truncation analysis\n",
        f"Tokenizer: `{TOKENIZER_ID}`",
        f"Cohort notes: {n:,}",
        f"Notes with a diagnosis section: {n_with_section:,} ({pct_with_section:.1f}%)\n",
        "## Diagnosis section loss by token cap\n",
        "All percentages are on the **same cohort denominator** (n = {:,} notes).".format(n),
        "",
        "| Cap | % all notes over cap | % all notes lose diagnosis | % notes-with-section lose diagnosis | % long notes with section lose it |",
        "|---:|---:|---:|---:|---:|",
    ]
    for cap in CAPS:
        s = per_cap[cap]
        md_lines.append(
            f"| {cap} | {s['pct_notes_over_cap']:.1f}% | "
            f"{s['pct_all_notes_lost']:.1f}% | "
            f"{s['pct_notes_with_section_lost']:.1f}% | "
            f"{s['pct_long_notes_with_section_lost']:.1f}% |"
        )

    OUT_MD.write_text("\n".join(md_lines) + "\n")
    print(f"Wrote {OUT_MD}", file=sys.stderr)

    print("\n=== Summary ===")
    for cap in CAPS:
        s = per_cap[cap]
        print(f"Cap {cap}: {s['pct_all_notes_lost']:.1f}% of all notes lose the diagnosis section")


if __name__ == "__main__":
    main()
    main()

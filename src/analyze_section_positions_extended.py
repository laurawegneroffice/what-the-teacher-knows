"""Extended section analysis: locate each of a broader set of headers, report the
share of cohort notes carrying the header, the median token position at which the
header appears, the 10th and 90th percentile positions, and the median section
length in tokens (measured as the distance to the next detected header, or end of
note).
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
OUT_JSON = REPO / "results" / "section_positions_extended.json"
OUT_MD = REPO / "results" / "section_positions_extended.md"
TOKENIZER_ID = "Qwen/Qwen2.5-32B-Instruct"

NOTE_CANDIDATES = [
    DATA_ROOT + "/mimic_notes/discharge.csv.gz",
]

# All headers we know appear in MIMIC-IV discharge summaries.
# Ordered roughly by their typical position in a note.
SECTION_HEADERS = [
    "Chief Complaint",
    "Major Surgical or Invasive Procedure",
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Hospital Course",
    "Medications on Admission",
    "Discharge Medications",
    "Discharge Disposition",
    "Discharge Diagnosis",
    "Final Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
]


def first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def make_pattern(header):
    # Case-insensitive, at line start (allowing whitespace), allow Diagnosis/Diagnoses
    h = re.escape(header).replace("Diagnosis", "Diagnos[ie]s")
    return re.compile(r"(?im)^[ \t]*" + h + r"\b")


def main():
    note_path = first_existing(NOTE_CANDIDATES)
    if note_path is None:
        sys.exit(f"ERROR: discharge.csv.gz not found")

    print(f"Loading tokenizer {TOKENIZER_ID}...", file=sys.stderr)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, trust_remote_code=True)

    print(f"Loading cohort...", file=sys.stderr)
    cohort = pd.read_parquet(COHORT)
    cohort_ids = set(int(h) for h in cohort["hadm_id"])

    print(f"Loading notes...", file=sys.stderr)
    notes = pd.read_csv(note_path, usecols=["hadm_id", "note_seq", "text"], low_memory=False)
    notes = notes[notes["hadm_id"].isin(cohort_ids)]
    notes = notes.sort_values(["hadm_id", "note_seq"]).groupby("hadm_id")["text"].first().reset_index()
    n_total = len(notes)
    print(f"Matched {n_total:,} cohort notes", file=sys.stderr)

    patterns = {h: make_pattern(h) for h in SECTION_HEADERS}

    # Per-section, per-note: (found, start_token, length_tokens)
    results = {h: {"n_found": 0, "start_tokens": [], "length_tokens": []} for h in SECTION_HEADERS}

    for i, row in enumerate(notes.itertuples()):
        if i % 5000 == 0:
            print(f"  {i:,}/{n_total:,}", file=sys.stderr)
        text = row.text

        # Tokenize once with offset mapping for char->token conversion
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        total_tokens = len(enc["input_ids"])

        def char_to_token(char_pos):
            for j, (start, end) in enumerate(offsets):
                if start >= char_pos:
                    return j
            return total_tokens

        # Find first match char pos per header
        matches_char = {}
        for h, pat in patterns.items():
            m = pat.search(text)
            if m:
                matches_char[h] = m.start()

        # For each found header, compute token start and length (distance to next header or end)
        found_positions_sorted = sorted(matches_char.items(), key=lambda x: x[1])
        char_positions = [c for _, c in found_positions_sorted]
        for idx, (h, char_start) in enumerate(found_positions_sorted):
            token_start = char_to_token(char_start)
            # Next header start (if any) is char_positions[idx+1]
            if idx + 1 < len(char_positions):
                next_char = char_positions[idx + 1]
                token_end = char_to_token(next_char)
            else:
                token_end = total_tokens
            token_length = max(0, token_end - token_start)
            results[h]["n_found"] += 1
            results[h]["start_tokens"].append(token_start)
            results[h]["length_tokens"].append(token_length)

    # Build summary
    summary = []
    for h in SECTION_HEADERS:
        r = results[h]
        n = r["n_found"]
        pct = 100 * n / n_total
        if n > 0:
            starts = np.array(r["start_tokens"])
            lengths = np.array(r["length_tokens"])
            summary.append({
                "section": h,
                "pct_present": pct,
                "n_present": n,
                "start_p10": float(np.percentile(starts, 10)),
                "start_p50": float(np.percentile(starts, 50)),
                "start_p90": float(np.percentile(starts, 90)),
                "length_p50": float(np.percentile(lengths, 50)),
                "length_p90": float(np.percentile(lengths, 90)),
            })
        else:
            summary.append({
                "section": h,
                "pct_present": 0,
                "n_present": 0,
                "start_p10": None, "start_p50": None, "start_p90": None,
                "length_p50": None, "length_p90": None,
            })

    # Sort by median start position (excluding sections not found)
    summary_found = [s for s in summary if s["start_p50"] is not None]
    summary_found.sort(key=lambda s: s["start_p50"])

    payload = {
        "tokenizer": TOKENIZER_ID,
        "n_notes": n_total,
        "sections_ordered_by_median_start": summary_found,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Markdown output
    md = [
        "# Section positions in cohort discharge summaries",
        "",
        f"Tokenizer: `{TOKENIZER_ID}`  ",
        f"Cohort notes: {n_total:,}",
        "",
        "| Section | % of notes | Median start | 10th-90th percentile start | Median length | 90th percentile length |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in summary_found:
        md.append(
            f"| {s['section']} | {s['pct_present']:.1f}% | "
            f"{int(s['start_p50']):,} | "
            f"{int(s['start_p10']):,} - {int(s['start_p90']):,} | "
            f"{int(s['length_p50']):,} | {int(s['length_p90']):,} |"
        )
    OUT_MD.write_text("\n".join(md) + "\n")

    print("\n=== Summary ===", file=sys.stderr)
    for s in summary_found:
        start_p50 = int(s['start_p50']) if s['start_p50'] is not None else '-'
        length_p50 = int(s['length_p50']) if s['length_p50'] is not None else '-'
        print(f"  {s['section']:<40} {s['pct_present']:>5.1f}%  start={start_p50:>6}  length={length_p50:>5}", file=sys.stderr)


if __name__ == "__main__":
    main()
    main()

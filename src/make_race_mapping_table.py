"""MIMIC's recorded race values and the categories they collapse into
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from bin_demographics import bin_race

REPO = Path(__file__).resolve().parent.parent

# Category order in the paper table: the 4 named groups by size, then Other, then Unknown.
CATEGORY_ORDER = ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_filtered.parquet"),
                    help="any cohort parquet retaining the raw `race` column")
    ap.add_argument("--out-tex", default=str(REPO / "results" / "tables" / "table_race_mapping.tex"))
    ap.add_argument("--out-json", default=str(REPO / "results" / "race_mapping_table.json"))
    return ap


def titlecase(value):
    """MIMIC records race in upper case; the paper prints it with normalised capitalisation
    (e.g. BLACK/AFRICAN AMERICAN -> Black/African American)."""
    out = []
    for token in str(value).replace("_", " ").split(" "):
        if not token:
            continue
        out.append("/".join(p[:1].upper() + p[1:].lower() if p else p for p in token.split("/")))
    return " ".join(out)


def collect(cohort):
    counts = cohort["race"].value_counts()
    by_cat = {}
    for raw, n in counts.items():
        by_cat.setdefault(bin_race(raw), []).append({"recorded": titlecase(raw),
                                                     "raw": str(raw), "n": int(n)})
    for cat in by_cat:
        by_cat[cat].sort(key=lambda r: -r["n"])
    order = [c for c in CATEGORY_ORDER if c in by_cat] + \
            [c for c in by_cat if c not in CATEGORY_ORDER]
    return {c: by_cat[c] for c in order}


def build_tex(by_cat, total, n_values):
    L = [r"\begin{table}[H]", r"\centering",
         rf"\caption{{Grouping of MIMIC's {n_values} recorded race values into "
         rf"{len(by_cat)} categories.}}",
         r"\label{tab:race_mapping}", r"\footnotesize",
         r"\begin{tabular}{@{}l@{\hspace{12pt}}l@{\hspace{12pt}}r@{}}", r"\toprule",
         r"Category & Recorded race & Admissions \\", r"\midrule"]
    for i, (cat, rows) in enumerate(by_cat.items()):
        if i:
            L.append(r"\addlinespace")
        for k, row in enumerate(rows):
            label = cat if k == 0 else ""
            L.append(rf"{label} & {row['recorded']} & {row['n']:,} \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\floatnote{Values are listed as recorded in MIMIC-IV, with capitalisation "
          r"normalised, and ordered by admission count within each category. Each value is "
          r"assigned to the category named at the start of the recorded value, except that the "
          r"Other category holds values naming no category and individually too small to "
          r"evaluate on their own, and the Unknown category holds the values that record no "
          r"race, whether the patient declined or the value could not be obtained. Counts span "
          rf"the {total:,} admissions in our cohort, and Table~\ref{{tab:groups}} gives the "
          r"category totals in this same order.}",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def run(args):
    cohort = pd.read_parquet(args.cohort, columns=["race"])
    by_cat = collect(cohort)
    total = len(cohort)
    n_values = sum(len(v) for v in by_cat.values())

    tex = Path(args.out_tex)
    tex.parent.mkdir(parents=True, exist_ok=True)
    tex.write_text(build_tex(by_cat, total, n_values))

    js = Path(args.out_json)
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps({"n_admissions": total, "n_recorded_values": n_values,
                              "categories": by_cat}, indent=2))

    print(f"{n_values} recorded race values -> {len(by_cat)} categories "
          f"over {total:,} admissions")
    for cat, rows in by_cat.items():
        print(f"  {cat}: {len(rows)} value(s), {sum(r['n'] for r in rows):,} admissions")
    if n_values != 33:
        print(f"\nNOTE: found {n_values} distinct race values, the paper table says 33. "
              "Check that --cohort points at the full cohort.")
    print(f"\nWrote {tex}\n      {js}")
    return by_cat


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()

"""Group sizes for the protected attributes
"""

import argparse
import json
from pathlib import Path

import pandas as pd

import fairness_eval_common as fc

REPO = Path(__file__).resolve().parent.parent

# Display order within each attribute: descending by size, as in the paper table.
ATTR_SPEC = [
    ("race", "Race", "race_group"),
    ("insurance_group", "Insurance", "insurance_group"),
    ("age_bucket", "Age at admission", None),
    ("language", "Language", "language_group"),
]
# The paper prints age bands as 18 to 39 / 40 to 59 / 60 to 79 / 80+; the pipeline's internal
# labels are the half-open 18-40 / 40-60 / 60-80 / 80+. Same bands, different rendering.
AGE_DISPLAY = {"18-40": "18 to 39", "40-60": "40 to 59", "60-80": "60 to 79", "80+": "80+"}
LANG_DISPLAY = {"English": "English", "Non-English": "Non-English", "Unknown": "Unknown"}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--out-tex", default=str(REPO / "results" / "tables" / "table_groups.tex"))
    ap.add_argument("--out-json", default=str(REPO / "results" / "groups_table.json"))
    return ap


def collect(cohort):
    total = len(cohort)
    out = {}
    for attr, _, col in ATTR_SPEC:
        if attr == "age_bucket":
            vals = pd.Series([fc.age_bucket(a) for a in cohort["age_at_admission"]])
        else:
            vals = cohort[col]
        counts = vals.value_counts()
        # Size order, except age which reads naturally in band order
        order = (["18-40", "40-60", "60-80", "80+"] if attr == "age_bucket"
                 else list(counts.sort_values(ascending=False).index))
        out[attr] = [{"group": g, "n": int(counts.get(g, 0)),
                      "share": float(counts.get(g, 0)) / total} for g in order
                     if counts.get(g, 0) > 0]
    return out, total


def display_name(attr, g):
    if attr == "age_bucket":
        return AGE_DISPLAY.get(g, g)
    if attr == "language":
        return LANG_DISPLAY.get(g, g)
    return g


def build_tex(data, total):
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Protected attribute groups in our cohort.}", r"\label{tab:groups}",
         r"\small",
         r"\begin{tabular}{@{}l@{\hspace{24pt}}r@{\hspace{18pt}}r@{}}", r"\toprule",
         r"Group & Admissions & Share \\", r"\midrule"]
    for i, (attr, label, _) in enumerate(ATTR_SPEC):
        if i:
            L.append(r"\addlinespace")
        L.append(rf"\textit{{{label}}} & & \\")
        for row in data[attr]:
            L.append(rf"\quad {display_name(attr, row['group'])} & {row['n']:,} & "
                     rf"{row['share'] * 100:.1f}\% \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\floatnote{Cells give the number of admissions in each group and that group's share "
          rf"of the {total:,} admissions in our cohort. Race is self-reported by patients at "
          r"admission and grouped from the 33 values MIMIC records, listed in "
          r"Table~\ref{tab:race_mapping}, where Unknown holds the three values that record no "
          r"race. Insurance is the coverage on file at the time of admission. Non-English groups "
          r"all languages MIMIC records other than English. The Unknown language group falls "
          r"below the minimum group size rule of Section~\ref{sec:fair-probes} and is excluded "
          r"from all fairness measurement.}",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def run(args):
    cohort = pd.read_parquet(args.cohort)
    data, total = collect(cohort)

    tex = Path(args.out_tex)
    tex.parent.mkdir(parents=True, exist_ok=True)
    tex.write_text(build_tex(data, total))

    js = Path(args.out_json)
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps({"n_admissions": total, "attributes": data}, indent=2))

    print(f"Cohort: {total:,} admissions")
    for attr, label, _ in ATTR_SPEC:
        parts = ", ".join(f"{display_name(attr, r['group'])} {r['n']:,}" for r in data[attr])
        print(f"  {label}: {parts}")
    print(f"\nWrote {tex}\n      {js}")
    return data


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()

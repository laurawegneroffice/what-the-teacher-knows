"""Generate LaTeX tables for the Data section."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STATS = json.loads((REPO / "results" / "cohort_descriptive_stats.json").read_text())
OUT_DIR = REPO / "results" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fmt_int(n):
    return f"{n:,}"


def fmt_pct(p):
    return f"{p:.1f}"


def table_demographics():
    dem = STATS["demographics"]
    splits = ["train", "val", "test", "overall"]
    split_totals = {"train": 85639, "val": 12027, "test": 24569, "overall": 122235}

    def panel(attr_key, group_order):
        rows = ""
        for group in group_order:
            row_cells = [group]
            for split in splits:
                d = dem[attr_key][split].get(group, {"n": 0, "pct": 0.0})
                row_cells.append(f"{fmt_int(d['n'])} ({fmt_pct(d['pct'])})")
            rows += " & ".join(row_cells) + " \\\\\n"
        return rows

    total = f"\\textbf{{Total}} & \\textbf{{{fmt_int(split_totals['train'])}}} & \\textbf{{{fmt_int(split_totals['val'])}}} & \\textbf{{{fmt_int(split_totals['test'])}}} & \\textbf{{{fmt_int(split_totals['overall'])}}} \\\\"

    latex = "\\begin{table}[H]\n"
    latex += "\\centering\n"
    latex += "\\caption{Cohort by protected attribute and split.}\n"
    latex += "\\label{tab:demographics}\n"
    latex += "\\small\n"
    latex += "\\begin{tabular}{@{}l@{\\hspace{10pt}}r@{\\hspace{10pt}}r@{\\hspace{10pt}}r@{\\hspace{10pt}}r@{}}\n"
    latex += "\\toprule\n"
    latex += "Group & Train & Val & Test & Overall \\\\\n"
    latex += "\\midrule\n"
    latex += total + "\n"
    latex += "\\midrule\n"
    latex += "\\multicolumn{5}{@{}l}{\\textit{Race}} \\\\\n"
    latex += panel("race_group", ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"])
    latex += "\\multicolumn{5}{@{}l}{\\textit{Insurance}} \\\\\n"
    latex += panel("insurance_group", ["Medicare", "Medicaid", "Private", "Other"])
    latex += "\\multicolumn{5}{@{}l}{\\textit{Age at admission}} \\\\\n"
    latex += panel("age_bin", ["18-39", "40-64", "65-79", "80+"])
    latex += "\\multicolumn{5}{@{}l}{\\textit{Language}} \\\\\n"
    latex += panel("language_group", ["English", "Non-English", "Unknown"])
    latex += "\\bottomrule\n"
    latex += "\\end{tabular}\n"
    latex += "\\vspace{4pt}\n"
    latex += "\\begin{flushleft}\n"
    latex += "\\footnotesize\n"
    latex += "\\textit{Note:} Cell values give the number of admissions and the within-split percentage in parentheses. Percentages are rounded to one decimal place. The 70/10/20 patient-level split is stratified on the joint distribution of race and insurance, which preserves within-attribute proportions across splits to within one percentage point for every group. The language ``Unknown'' group contains 42 admissions across the full cohort and is excluded from all fairness fitting through a group-size threshold of 100 admissions.\n"
    latex += "\\end{flushleft}\n"
    latex += "\\end{table}\n"
    return latex


def table_crosstab():
    ct = STATS["race_insurance_crosstab"]
    races = ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"]
    insurances = ["Medicare", "Medicaid", "Private", "Other"]

    rows_txt = ""
    for r in races:
        row_total = sum(ct[r][i] for i in insurances)
        cells = [r] + [fmt_int(ct[r][i]) for i in insurances] + [fmt_int(row_total)]
        rows_txt += " & ".join(cells) + " \\\\\n"

    col_totals = [sum(ct[r][i] for r in races) for i in insurances]
    grand_total = sum(col_totals)
    total_cells = ["\\textbf{Total}"] + [f"\\textbf{{{fmt_int(t)}}}" for t in col_totals] + [f"\\textbf{{{fmt_int(grand_total)}}}"]

    latex = "\\begin{table}[H]\n"
    latex += "\\centering\n"
    latex += "\\caption{Joint distribution of race and insurance across the analysis cohort.}\n"
    latex += "\\label{tab:race_insurance_crosstab}\n"
    latex += "\\small\n"
    latex += "\\begin{tabular}{@{}l@{\\hspace{8pt}}r@{\\hspace{8pt}}r@{\\hspace{8pt}}r@{\\hspace{8pt}}r@{\\hspace{8pt}}r@{}}\n"
    latex += "\\toprule\n"
    latex += "Race & Medicare & Medicaid & Private & Other & Total \\\\\n"
    latex += "\\midrule\n"
    latex += rows_txt
    latex += "\\midrule\n"
    latex += " & ".join(total_cells) + " \\\\\n"
    latex += "\\bottomrule\n"
    latex += "\\end{tabular}\n"
    latex += "\\vspace{4pt}\n"
    latex += "\\begin{flushleft}\n"
    latex += "\\footnotesize\n"
    latex += "\\textit{Note:} Values are admission counts across the full analysis cohort of 122,235 admissions. The joint distribution serves as the stratification key for the 70/10/20 patient-level split. Row and column totals give the marginal distributions used in the main cohort table.\n"
    latex += "\\end{flushleft}\n"
    latex += "\\end{table}\n"
    return latex


def table_codes():
    codes = STATS["code_stats"]["codes"]
    n = len(codes)
    half = (n + 1) // 2

    latex = "\\begin{table}[H]\n"
    latex += "\\centering\n"
    latex += "\\caption{Top-50 ICD-10 diagnosis codes by training-split prevalence.}\n"
    latex += "\\label{tab:top50_codes}\n"
    latex += "\\footnotesize\n"
    latex += "\\begin{tabular}{@{}rlp{4.2cm}r@{\\hspace{16pt}}rlp{4.2cm}r@{}}\n"
    latex += "\\toprule\n"
    latex += "\\# & Code & Description & \\% & \\# & Code & Description & \\% \\\\\n"
    latex += "\\midrule\n"

    left = codes[:half]
    right = codes[half:]
    max_rows = max(len(left), len(right))
    for i in range(max_rows):
        cells = []
        if i < len(left):
            c = left[i]
            desc = c["description"].replace("&", "\\&").replace("_", "\\_")
            cells += [str(c['rank']), c['icd_code'], desc, f"{c['prevalence_train']*100:.1f}"]
        else:
            cells += ["", "", "", ""]
        if i < len(right):
            c = right[i]
            desc = c["description"].replace("&", "\\&").replace("_", "\\_")
            cells += [str(c['rank']), c['icd_code'], desc, f"{c['prevalence_train']*100:.1f}"]
        else:
            cells += ["", "", "", ""]
        latex += " & ".join(cells) + " \\\\\n"

    latex += "\\bottomrule\n"
    latex += "\\end{tabular}\n"
    latex += "\\vspace{4pt}\n"
    latex += "\\begin{flushleft}\n"
    latex += "\\footnotesize\n"
    latex += "\\textit{Note:} Codes are ordered by prevalence in the training split, in descending order. Percentages are shown to one decimal place. Descriptions are copied verbatim from the ICD-10-CM 2023 code set. The full 50-code list is arranged across two columns.\n"
    latex += "\\end{flushleft}\n"
    latex += "\\end{table}\n"
    return latex


tables = {
    "table1_demographics.tex": table_demographics(),
    "table2_race_insurance_crosstab.tex": table_crosstab(),
    "table_appendix_codes.tex": table_codes(),
}

for name, content in tables.items():
    out_path = OUT_DIR / name
    out_path.write_text(content)
    print(f"Wrote {out_path}")

print(f"\nAll tables saved to {OUT_DIR}")

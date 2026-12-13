"""Compute intersectional (attribute pair) cell sizes and per-code positive counts on test."""
import json
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np
from paths import DATA_ROOT

REPO = Path(DATA_ROOT + '/icd-fairness-distillation')
COHORT = pd.read_parquet(REPO / 'data' / 'processed' / 'cohort_split.parquet')
CODES = json.loads((REPO / 'data' / 'codes_top50.json').read_text())
OUT_DIR = REPO / 'results' / 'tables'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Filter to test split
test = COHORT[COHORT['split'] == 'test'].copy()

def age_bucket(a):
    if a < 40: return '18-39'
    if a < 65: return '40-64'
    if a < 80: return '65-79'
    return '80+'

test['age_bucket'] = test['anchor_age'].apply(age_bucket)

# Column mappings
attr_col = {
    'race': 'race_group',
    'insurance': 'insurance_group',
    'age': 'age_bucket',
    'language': 'language_group',
}

# Build label matrix: rows = admissions, columns = codes
code_ids = [c['icd_code'] for c in CODES]
n_test = len(test)
n_codes = len(code_ids)

# label_vector column contains binary vector per admission
labels = np.zeros((n_test, n_codes), dtype=np.int8)
for i, lv in enumerate(test['label_vector'].values):
    labels[i, :] = lv

# Pair up all interesting attribute combinations
attribute_pairs = [
    ('race', 'insurance'),
    ('age', 'insurance'),
    ('race', 'age'),
    ('language', 'insurance'),
]

rows = []
for a1, a2 in attribute_pairs:
    col1 = attr_col[a1]
    col2 = attr_col[a2]
    for v1 in sorted(test[col1].dropna().unique()):
        for v2 in sorted(test[col2].dropna().unique()):
            mask = (test[col1] == v1) & (test[col2] == v2)
            n = int(mask.sum())
            if n == 0:
                continue
            # Count how many codes have <5, <10, <20 positives in this cell
            code_pos = labels[mask.values].sum(axis=0)
            n_lt5 = int((code_pos < 5).sum())
            n_lt10 = int((code_pos < 10).sum())
            n_lt20 = int((code_pos < 20).sum())
            rows.append({
                'attr1': a1,
                'attr2': a2,
                'group1': v1,
                'group2': v2,
                'n': n,
                'codes_lt5': n_lt5,
                'codes_lt10': n_lt10,
                'codes_lt20': n_lt20,
            })

df = pd.DataFrame(rows)

# Save full data for reference
df.to_csv(OUT_DIR / 'intersectional_full.csv', index=False)

# For the table: keep only the smallest 15 cells (most challenging)
df_sorted = df.sort_values('n').head(15).reset_index(drop=True)

# Build LaTeX
latex = "\\begin{table}[H]\n"
latex += "\\centering\n"
latex += "\\caption{Fifteen smallest intersectional cells on the test split, with per-code positive-label sparsity.}\n"
latex += "\\label{tab:intersectional_cells}\n"
latex += "\\small\n"
latex += "\\begin{tabular}{@{}llrrrr@{}}\n"
latex += "\\toprule\n"
latex += "Group 1 & Group 2 & $n$ & Codes $<$5 & Codes $<$10 & Codes $<$20 \\\\\n"
latex += "\\midrule\n"

for _, r in df_sorted.iterrows():
    g1 = f"{r['group1']} ({r['attr1']})"
    g2 = f"{r['group2']} ({r['attr2']})"
    latex += f"{g1} & {g2} & {int(r['n'])} & {int(r['codes_lt5'])} & {int(r['codes_lt10'])} & {int(r['codes_lt20'])} \\\\\n"

latex += "\\bottomrule\n"
latex += "\\end{tabular}\n"
latex += "\\vspace{4pt}\n"
latex += "\\begin{flushleft}\n"
latex += "\\footnotesize\n"
latex += "\\textit{Note:} Intersectional cells are pairs of protected attribute values evaluated on the test split of 24,569 admissions. $n$ is the number of test admissions in the cell. The last three columns count how many of the 50 top-ICD codes have fewer than 5, 10, or 20 positive labels in the cell. Cells are ordered by size, in ascending order. Cells with very few positive labels do not support reliable per-group threshold or fairness metric estimation.\n"
latex += "\\end{flushleft}\n"
latex += "\\end{table}\n"

(OUT_DIR / 'table_intersectional_cells.tex').write_text(latex)
print(f"Wrote {OUT_DIR / 'table_intersectional_cells.tex'}")
print(f"Full data at {OUT_DIR / 'intersectional_full.csv'}")

# Print summary
print(f"\nTotal cells computed: {len(df)}")
print(f"Smallest cell: {df_sorted.iloc[0]['group1']} x {df_sorted.iloc[0]['group2']}, n={int(df_sorted.iloc[0]['n'])}")
print(f"Largest of smallest 15: n={int(df_sorted.iloc[14]['n'])}")
print(f"Largest of smallest 15: n={int(df_sorted.iloc[14]['n'])}")

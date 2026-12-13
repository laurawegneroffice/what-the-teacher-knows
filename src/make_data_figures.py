"""Generate figures for the Data section."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
STATS = json.loads((REPO / "results" / "cohort_descriptive_stats.json").read_text())
OUT_DIR = REPO / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Prevalence distribution across top-50 codes
codes = STATS["code_stats"]["codes"]
prevalences = [c["prevalence_train"] * 100 for c in codes]
ranks = [c["rank"] for c in codes]

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(ranks, prevalences, color='#4a6fa5', width=0.8)
ax.set_xlabel("Code rank")
ax.set_ylabel("Prevalence (% of admissions)")
ax.set_xticks([1, 10, 20, 30, 40, 50])
ax.grid(True, alpha=0.3, axis='y')
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(OUT_DIR / "code_prevalence_distribution.pdf", bbox_inches='tight')
plt.close()
print(f"Wrote code prevalence figure to {OUT_DIR}")


# Note length histogram
# We don't have per-note token counts in the JSON, only summary stats
# So show percentile summary as annotated line
percentiles = STATS["note_token_lengths"]["percentiles"]

fig, ax = plt.subplots(figsize=(7, 3))
pcts = [5, 25, 50, 75, 95, 99]
tokens = [percentiles[str(p)] for p in pcts]
ax.plot(pcts, tokens, marker='o', color='#4a6fa5')

# Custom annotation offsets per percentile to avoid overlap with the plot line
offsets = {5: (2, 10), 25: (2, 10), 50: (2, 10), 75: (2, 15), 95: (-35, 6), 99: (-36, -8)}
for p, t in zip(pcts, tokens):
    ax.annotate(f"{int(t):,}", (p, t), textcoords="offset points", xytext=offsets[p], fontsize=8)

ax.set_xlabel("Percentile of the cohort (%)")
ax.set_ylabel("Token count")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "note_length_percentiles.pdf", bbox_inches='tight')
plt.close()
print(f"Wrote note length figure to {OUT_DIR}")

print(f"\nAll figures saved to {OUT_DIR}")

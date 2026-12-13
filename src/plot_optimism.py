"""Per-code validation vs test constraint values
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fairness_eval_common as fc
from paths import SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path(SCRATCH_ROOT)

PANEL_ORDER = ["demographic_parity", "equal_opportunity", "f1_diff", "recall_min"]
ATTR_COLOUR = {"race": "#4C72B0", "insurance_group": "#DD8452",
               "age_bucket": "#55A868", "language": "#C44E52"}
ATTR_MARKER = {"race": "o", "insurance_group": "s", "age_bucket": "^", "language": "D"}
FLOOR_EPS = 1e-4          # log axes cannot show 0; values below this are drawn at this value


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["probes", "postproc"], required=True)
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--fair-dir", default=str(SCRATCH / "fair_probes_linear_L2"))
    ap.add_argument("--probes-dir", default=str(SCRATCH / "probes_sklearn_linear_L2"))
    ap.add_argument("--postproc-dir", default=str(SCRATCH / "fair_student_pathb"),
                    help="fair_student_pathb --out-dir; the student-id level is appended")
    ap.add_argument("--student-id", default="primary",
                    help="subdirectory fair_student_pathb wrote under (its --student-id)")
    ap.add_argument("--out-pdf", default="", help="default: figures/fig_{optimism,postproc_optimism}.pdf")
    ap.add_argument("--out-json", default="", help="the plotted per-code values")
    return ap


# ---- value extraction -----------------------------------------------------------------

def values_from_predictions(pred, true, garr, groups, constraint, codes):
    """Per-code constraint value from a binary prediction matrix."""
    out = {}
    for j, code in enumerate(codes):
        by_group = fc.per_group_metrics(true[:, j], pred[:, j], garr, groups)
        out[code] = fc.constraint_metric(by_group, constraint)
    return out


def values_from_json_block(per_code, constraint):
    """Per-code constraint value from a stored per_code block's fair.by_group counts."""
    out = {}
    for code, entry in (per_code or {}).items():
        by_group = ((entry or {}).get("fair") or {}).get("by_group") or {}
        out[code] = fc.constraint_metric(by_group, constraint) if by_group else float("nan")
    return out


def collect_probes(args, codes, cohort):
    """(attr, constraint) -> {code: (val_value, test_value)} for the fair probes."""
    fair_root = Path(args.fair_dir) / args.teacher_id
    probe_test = Path(args.probes_dir) / args.teacher_id / "predictions_test_long.parquet"
    if not probe_test.exists():
        raise SystemExit(f"ERROR: probe test probabilities required at {probe_test}")

    _, label_of, subject_of = fc.load_split_labels(args.cohort, "test")
    hadm, prob = fc.load_long(probe_test, codes, value="prob")
    hadm, prob, true, _ = fc.align(hadm, np.nan_to_num(prob, nan=0.0), label_of, subject_of)

    out, missing = {}, []
    for attr in fc.ATTRS:
        g_of = fc.attr_values(cohort, attr)
        garr = np.array([g_of.get(int(h)) for h in hadm], dtype=object)
        for con in fc.CONSTRAINTS:
            jp = fair_root / f"thresholds_{attr}_{con}.json"
            if not jp.exists():
                missing.append(str(jp))
                continue
            payload = fc.load_thresholds_json(jp)
            groups = fc.groups_present(payload, attr, garr)

            val_vals = values_from_json_block(payload.get("per_code"), con)

            g_map = {int(h): g for h, g in zip(hadm, garr)}
            pred, valid = fc.apply_group_thresholds(prob, hadm, g_map, payload, codes)
            pred = pred.copy()
            pred[~valid] = 0
            test_vals = values_from_predictions(pred[valid], true[valid], garr[valid],
                                                groups, con, codes)
            out[(attr, con)] = {c: (val_vals.get(c, float("nan")),
                                    test_vals.get(c, float("nan"))) for c in codes}
    return out, missing


def collect_postproc(args, codes, cohort):
    """(attr, constraint) -> {code: (val_value, test_value)} for the post-processed student."""
    # fair_student_pathb.py writes to <out-dir>/<student-id>/, so the real layout is
    # fair_student_pathb/primary/. Accept that, a flat layout, or a teacher-id level.
    base = Path(args.postproc_dir)
    marker = "thresholds_race_demographic_parity.json"
    root = next((r for r in (base / args.student_id, base, base / args.teacher_id)
                 if (r / marker).exists()), base / args.student_id)

    _, val_label, val_subj = fc.load_split_labels(args.cohort, "val")
    _, test_label, test_subj = fc.load_split_labels(args.cohort, "test")

    out, missing = {}, []
    for attr in fc.ATTRS:
        g_of = fc.attr_values(cohort, attr)
        for con in fc.CONSTRAINTS:
            tag = f"{attr}_{con}"
            paths = {"val": root / f"predictions_val_{tag}.parquet",
                     "test": root / f"predictions_test_{tag}.parquet"}
            if not all(p.exists() for p in paths.values()):
                missing.append(str(paths["test"]))
                continue
            per_split = {}
            for split, path in paths.items():
                label_of = val_label if split == "val" else test_label
                subj_of = val_subj if split == "val" else test_subj
                h, mat = fc.load_long(path, codes, value="pred")
                h, mat, true, _ = fc.align(h, np.nan_to_num(mat, nan=0.0), label_of, subj_of)
                garr = np.array([g_of.get(int(x)) for x in h], dtype=object)
                jp = root / f"thresholds_{tag}.json"
                payload = fc.load_thresholds_json(jp) if jp.exists() else {}
                groups = fc.groups_present(payload, attr, garr)
                per_split[split] = values_from_predictions((mat > 0.5).astype(np.int8), true,
                                                           garr, groups, con, codes)
            out[(attr, con)] = {c: (per_split["val"].get(c, float("nan")),
                                    per_split["test"].get(c, float("nan"))) for c in codes}
    return out, missing


# ---- plotting -------------------------------------------------------------------------

def to_plot_space(value, constraint):
    """Gap constraints plot as-is; minimum recall plots the shortfall below the 0.5 floor."""
    if value is None or not np.isfinite(value):
        return np.nan
    if constraint == "recall_min":
        return fc.CONSTRAINT_VALUE["recall_min"] - value
    return value


def draw(data, arm, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 9.0))
    for ax, con in zip(axes.ravel(), PANEL_ORDER):
        log = con != "recall_min"
        req = fc.CONSTRAINT_VALUE[con]
        xs_all, ys_all = [], []

        for attr in fc.ATTRS:
            pairs = data.get((attr, con))
            if not pairs:
                continue
            xs, ys = [], []
            for v, t in pairs.values():
                x, y = to_plot_space(v, con), to_plot_space(t, con)
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                if log:
                    x, y = max(x, FLOOR_EPS), max(y, FLOOR_EPS)
                xs.append(x)
                ys.append(y)
            if not xs:
                continue
            ax.scatter(xs, ys, s=16, alpha=0.65, linewidths=0.4, edgecolors="white",
                       color=ATTR_COLOUR[attr], marker=ATTR_MARKER[attr],
                       label=fc.ATTR_LABEL[attr])
            xs_all += xs
            ys_all += ys

        if xs_all:
            lo = min(min(xs_all), min(ys_all))
            hi = max(max(xs_all), max(ys_all))
            if log:
                lo, hi = max(lo * 0.6, FLOOR_EPS), hi * 1.6
                ax.set_xscale("log")
                ax.set_yscale("log")
            else:
                pad = 0.05 * (hi - lo or 1.0)
                lo, hi = lo - pad, hi + pad
            ax.plot([lo, hi], [lo, hi], color="#333333", lw=0.9, zorder=1)   # identity
            if log:
                ax.axvline(req, ls=":", lw=0.8, color="#777777")
                ax.axhline(req, ls=":", lw=0.8, color="#777777")
            else:
                ax.axvline(0.0, ls=":", lw=0.8, color="#777777")
                ax.axhline(0.0, ls=":", lw=0.8, color="#777777")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)

        ax.set_title(fc.CONSTRAINT_LABEL[con], fontsize=10)
        ax.set_xlabel("Validation" + ("" if log else " shortfall below 0.5"), fontsize=9)
        ax.set_ylabel("Test" + ("" if log else " shortfall below 0.5"), fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)

    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(labels),
                   frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.035, 1, 1))

    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def run(args):
    codes = fc.load_codes(args.codes)
    cohort = pd.read_parquet(args.cohort)

    if args.arm == "probes":
        data, missing = collect_probes(args, codes, cohort)
        default_pdf = REPO / "results" / "figures" / "fig_optimism.pdf"
    else:
        data, missing = collect_postproc(args, codes, cohort)
        default_pdf = REPO / "results" / "figures" / "fig_postproc_optimism.pdf"

    if not data:
        raise SystemExit("ERROR: no (attribute, constraint) inputs found; nothing to plot.\n"
                         + "\n".join(f"  missing {m}" for m in missing))
    for m in missing:
        print(f"[miss] {m}")

    out_pdf = draw(data, args.arm, Path(args.out_pdf) if args.out_pdf else default_pdf)

    payload = {"arm": args.arm, "n_configs": len(data),
               "requirement": fc.CONSTRAINT_VALUE, "missing": missing,
               "values": {f"{a}_{c}": {code: {"val": v, "test": t}
                                       for code, (v, t) in pairs.items()}
                          for (a, c), pairs in data.items()}}
    out_json = Path(args.out_json) if args.out_json else \
        REPO / "results" / f"optimism_{args.arm}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(fc.clean_nan(payload), indent=2))

    worse = sum(1 for (a, c), pairs in data.items() for v, t in pairs.values()
                if np.isfinite(v) and np.isfinite(t)
                and to_plot_space(t, c) > to_plot_space(v, c))
    total = sum(1 for pairs in data.values() for v, t in pairs.values()
                if np.isfinite(v) and np.isfinite(t))
    print(f"\nPlotted {len(data)} configurations across {len(codes)} codes. "
          f"{worse}/{total} code-configurations moved further from the constraint on test.")
    print(f"Wrote {out_pdf}\n      {out_pdf.with_suffix('.png')}\n      {out_json}")
    return payload


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
    main()

"""Median per-code F1 by group, probes vs primary student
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

DEFAULT_PROBE_PRED = SCRATCH / "probes_sklearn_linear_L2" / "qwen2.5-32b" / "predictions_test_long.parquet"
DEFAULT_PROBE_THR = SCRATCH / "probes_sklearn_linear_L2" / "qwen2.5-32b" / "tuned_thresholds.json"
DEFAULT_STUDENT_PRED = SCRATCH / "external_primary" / "predictions_test.parquet"
DEFAULT_STUDENT_THR = SCRATCH / "external_primary" / "tuned_thresholds.json"

AGE_DISPLAY = {"18-40": "18 to 39", "40-60": "40 to 59", "60-80": "60 to 79", "80+": "80 and above"}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--probe-predictions", default=str(DEFAULT_PROBE_PRED))
    ap.add_argument("--probe-thresholds", default=str(DEFAULT_PROBE_THR))
    ap.add_argument("--student-predictions", default=str(DEFAULT_STUDENT_PRED))
    ap.add_argument("--student-thresholds", default=str(DEFAULT_STUDENT_THR))
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-tex", default=str(REPO / "results" / "tables" / "table_group_differences.tex"))
    ap.add_argument("--out-json", default=str(REPO / "results" / "group_differences.json"))
    ap.add_argument("--out-md", default=str(REPO / "results" / "group_differences.md"))
    return ap


def binarize(pred_path, thr_path, codes, label_of, subject_of):
    hadm, prob = fc.load_long(pred_path, codes, value="prob")
    hadm, prob, true, subjects = fc.align(hadm, np.nan_to_num(prob, nan=0.0), label_of, subject_of)
    thr_map = json.loads(Path(thr_path).read_text())
    thr = np.array([float(thr_map.get(c, 0.5)) for c in codes], dtype=np.float64)
    return hadm, (prob >= thr).astype(np.int8), true, subjects


def median_group_f1(true, pred, garr, groups):
    """{group: median across codes of that group's per-code F1}."""
    out = {}
    for g in groups:
        m = garr == g
        if not m.any():
            out[g] = float("nan")
            continue
        t, p = true[m], pred[m]
        tp = ((p == 1) & (t == 1)).sum(0).astype(np.float64)
        fp = ((p == 1) & (t == 0)).sum(0).astype(np.float64)
        fn = ((p == 0) & (t == 1)).sum(0).astype(np.float64)
        denom = 2 * tp + fp + fn
        with np.errstate(invalid="ignore", divide="ignore"):
            f1 = np.where(denom > 0, 2 * tp / denom, np.nan)
        out[g] = float(np.nanmedian(f1)) if np.isfinite(f1).any() else float("nan")
    return out


def spread(medians):
    v = [x for x in medians.values() if np.isfinite(x)]
    return (max(v) - min(v)) if len(v) > 1 else float("nan")


def run(args):
    codes = fc.load_codes(args.codes)
    cohort, label_of, subject_of = fc.load_split_labels(args.cohort, args.split)

    ph, ppred, ptrue, psubj = binarize(args.probe_predictions, args.probe_thresholds,
                                       codes, label_of, subject_of)
    sh, spred, strue, ssubj = binarize(args.student_predictions, args.student_thresholds,
                                       codes, label_of, subject_of)

    # A paired spread difference requires identical admissions in identical order.
    if list(ph) != list(sh):
        common = sorted(set(ph) & set(sh))
        if not common:
            raise SystemExit("ERROR: probe and student predictions share no admissions")
        pi = {h: i for i, h in enumerate(ph)}
        si = {h: i for i, h in enumerate(sh)}
        pidx = np.array([pi[h] for h in common])
        sidx = np.array([si[h] for h in common])
        ph, ppred, ptrue, psubj = np.array(common), ppred[pidx], ptrue[pidx], psubj[pidx]
        spred, strue = spred[sidx], strue[sidx]
        print(f"NOTE: restricted to the {len(common):,} admissions both models scored")
    true, subjects = ptrue, psubj

    results = {"split": args.split, "n_admissions": int(len(ph)),
               "n_patients": int(len(np.unique(subjects))),
               "n_bootstrap": args.n_bootstrap, "seed": args.seed, "attributes": {}}

    for attr in fc.ATTRS:
        g_of = fc.attr_values(cohort, attr)
        garr = np.array([g_of.get(int(h)) for h in ph], dtype=object)
        groups = [g for g in fc.GROUP_ORDER[attr] if (garr == g).any()]
        # Language 'Unknown' is excluded from all fairness measurement (min group size rule).
        if attr == "language":
            groups = [g for g in groups if g != "Unknown"]

        pm = median_group_f1(true, ppred, garr, groups)
        sm = median_group_f1(true, spred, garr, groups)
        p_spread, s_spread = spread(pm), spread(sm)

        boot_p = {g: [] for g in groups}
        boot_s = {g: [] for g in groups}
        boot_dspread = []
        for idx in fc.patient_index(subjects, args.seed, args.n_bootstrap):
            gb = garr[idx]
            pmb = median_group_f1(true[idx], ppred[idx], gb, groups)
            smb = median_group_f1(true[idx], spred[idx], gb, groups)
            for g in groups:
                boot_p[g].append(pmb[g])
                boot_s[g].append(smb[g])
            boot_dspread.append(spread(smb) - spread(pmb))

        results["attributes"][attr] = {
            "groups": groups,
            "probes": {g: {"median_f1": pm[g], "ci": fc.pctl_ci(boot_p[g])} for g in groups},
            "student": {g: {"median_f1": sm[g], "ci": fc.pctl_ci(boot_s[g])} for g in groups},
            "spread_probes": p_spread,
            "spread_student": s_spread,
            "spread_difference": s_spread - p_spread,
            "spread_difference_ci": fc.pctl_ci(boot_dspread),
        }
        d = results["attributes"][attr]
        print(f"[{attr}] spread probes {fc.fnum(p_spread)} vs student {fc.fnum(s_spread)}  "
              f"diff {fc.fnum(d['spread_difference'])} "
              f"[{fc.fnum(d['spread_difference_ci'][0])}, {fc.fnum(d['spread_difference_ci'][1])}]")

    write_outputs(results, args)
    return results


def display(attr, g):
    return AGE_DISPLAY.get(g, g) if attr == "age_bucket" else g


def build_tex(r):
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Median per-code F1 by group on the test split.}",
         r"\label{tab:group-differences}", r"\small", r"\setlength{\tabcolsep}{6pt}",
         r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"Group & Unconstrained probes & Primary student \\", r"\midrule"]
    for i, attr in enumerate(fc.ATTRS):
        at = r["attributes"].get(attr)
        if not at:
            continue
        if i:
            L.append(r"\addlinespace")
        L.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\textit{{{fc.ATTR_LABEL[attr]}}}}} \\")
        for g in at["groups"]:
            p, s = at["probes"][g], at["student"][g]
            L.append(rf"\quad {display(attr, g)} & {fc.tex_ci(p['median_f1'], p['ci'])} & "
                     rf"{fc.tex_ci(s['median_f1'], s['ci'])} \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\floatnote{Each cell is the median across the 50 test codes of that group's F1. "
          r"Both models use per-code thresholds tuned on the validation split. All groups are "
          rf"evaluated on the {r['n_admissions']:,} held-out test admissions. Brackets report "
          rf"95\% confidence intervals from {r['n_bootstrap']:,} patient-clustered bootstrap "
          r"resamples, and the interval on a difference between spreads is asymmetric, since a "
          r"difference between the highest and lowest group tends to widen under resampling.}",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def build_md(r):
    L = [f"# Median per-code F1 by group ({r['split']} split)\n",
         f"n = {r['n_admissions']:,} admissions, {r['n_patients']:,} patients. "
         f"{r['n_bootstrap']:,} patient-clustered bootstrap resamples, seed {r['seed']}.\n"]
    for attr in fc.ATTRS:
        at = r["attributes"].get(attr)
        if not at:
            continue
        L.append(f"## {fc.ATTR_LABEL[attr]}\n")
        L.append("| Group | Unconstrained probes | Primary student |")
        L.append("|---|---|---|")
        for g in at["groups"]:
            p, s = at["probes"][g], at["student"][g]
            L.append(f"| {display(attr, g)} | {fc.fnum(p['median_f1'])} "
                     f"[{fc.fnum(p['ci'][0])}, {fc.fnum(p['ci'][1])}] | "
                     f"{fc.fnum(s['median_f1'])} [{fc.fnum(s['ci'][0])}, {fc.fnum(s['ci'][1])}] |")
        ci = at["spread_difference_ci"]
        L.append(f"\nSpread: probes {fc.fnum(at['spread_probes'])}, "
                 f"student {fc.fnum(at['spread_student'])}, "
                 f"difference {fc.fnum(at['spread_difference'])} "
                 f"[{fc.fnum(ci[0])}, {fc.fnum(ci[1])}].\n")
    return "\n".join(L)


def write_outputs(results, args):
    for path, text in ((args.out_tex, build_tex(results)),
                       (args.out_md, build_md(results)),
                       (args.out_json, json.dumps(fc.clean_nan(results), indent=2))):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    print(f"\nWrote {args.out_tex}\n      {args.out_md}\n      {args.out_json}")


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
    main()

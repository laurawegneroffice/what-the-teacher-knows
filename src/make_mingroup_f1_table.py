"""Median lowest-group F1 across the three intervention points (Table: tab:mingroup-f1).

This is the levelling-up / levelling-down table. For each (attribute, constraint) it takes the
median across the 50 test codes of the LOWEST group's F1, for the fair probes, the fair
students and the post-processed student, each against its own comparator:

    fair probes     vs the unconstrained probes
    fair students   vs the matched control
    post-processed  vs the primary student

with the paired difference and a patient-clustered 95% CI.

Where the test predictions come from per arm:
  fair probes    -- probe test probabilities thresholded with the per-group thresholds fitted
                    on validation, since fair_probes only writes val and train
  fair students  -- predictions_test.parquet at 0.5, the threshold they were trained toward
  post-processed -- the `pred` column, which already has the fitted thresholds applied

Every quantity is recomputed from predictions rather than read from a stored `disparity`
field, which is wrong for f1_diff.

Writes results/tables/table_mingroup_f1.tex, plus JSON and markdown.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fairness_eval_common as fc
from paths import RESULTS_PKG, SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path(SCRATCH_ROOT)
TEACHER = "qwen2.5-32b"

ARMS = ["fair_probe", "fair_student", "postproc"]
ARM_LABEL = {"fair_probe": "Fair probe", "fair_student": "Fair student",
             "postproc": "Post-processed"}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-id", default=TEACHER)
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--probe-predictions", default="",
                    help="default: <probes-dir>/<teacher-id>/predictions_test_long.parquet")
    ap.add_argument("--probes-dir", default=str(SCRATCH / "probes_sklearn_linear_L2"))
    ap.add_argument("--fair-dir", default=str(SCRATCH / "fair_probes_linear_L2"))
    # Fair students come from the results package -- all 16. student_fair/ only has 12.
    ap.add_argument("--fair-student-dir",
                    default=RESULTS_PKG,
                    help="root holding <teacher-id>/<attr>_<constraint>/predictions_test.parquet")
    ap.add_argument("--postproc-dir", default=str(SCRATCH / "fair_student_pathb"),
                    help="fair_student_pathb --out-dir; the student-id level is appended")
    ap.add_argument("--student-id", default="primary",
                    help="subdirectory fair_student_pathb wrote under (its --student-id)")
    ap.add_argument("--student-predictions", default=str(SCRATCH / "external_primary" / "predictions_test.parquet"))
    ap.add_argument("--student-thresholds", default=str(SCRATCH / "external_primary" / "tuned_thresholds.json"))
    ap.add_argument("--control-predictions",
                    default=str(SCRATCH / "student_matched_control" / "matched_control"
                                / "matched_control" / "predictions_test.parquet"),
                    help="matched control student (unconstrained probes' decisions at 0.5). "
                         "The doubly-nested directory and the absence of a teacher-id level "
                         "are the verified cluster layout, not a typo.")
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-tex", default=str(REPO / "results" / "tables" / "table_mingroup_f1.tex"))
    ap.add_argument("--out-json", default=str(REPO / "results" / "mingroup_f1.json"))
    ap.add_argument("--out-md", default=str(REPO / "results" / "mingroup_f1.md"))
    return ap


def per_code_min_group_f1(true, pred, garr, groups):
    """For each code, the lowest group's F1. Returns a length-K array."""
    K = true.shape[1]
    best = np.full((len(groups), K), np.nan)
    for gi, g in enumerate(groups):
        m = garr == g
        if not m.any():
            continue
        t, p = true[m], pred[m]
        tp = ((p == 1) & (t == 1)).sum(0).astype(np.float64)
        fp = ((p == 1) & (t == 0)).sum(0).astype(np.float64)
        fn = ((p == 0) & (t == 1)).sum(0).astype(np.float64)
        denom = 2 * tp + fp + fn
        with np.errstate(invalid="ignore", divide="ignore"):
            best[gi] = np.where(denom > 0, 2 * tp / denom, np.nan)
    with np.errstate(invalid="ignore"):
        return np.nanmin(best, axis=0) if np.isfinite(best).any() else np.full(K, np.nan)


def median_min_group(true, pred, garr, groups):
    v = per_code_min_group_f1(true, pred, garr, groups)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")


def load_binary(path, codes, label_of, subject_of, thresholds=None, value="prob"):
    """Load a prediction parquet as a binary matrix aligned to the split.
    thresholds: None -> `value` is already binary; float -> fixed cut; dict -> per-code cut."""
    hadm, mat = fc.load_long(path, codes, value=value)
    mat = np.nan_to_num(mat, nan=0.0)
    hadm, mat, true, subjects = fc.align(hadm, mat, label_of, subject_of)
    if thresholds is None:
        pred = (mat > 0.5).astype(np.int8)          # already 0/1
    elif isinstance(thresholds, (int, float)):
        pred = (mat >= float(thresholds)).astype(np.int8)
    else:
        thr = np.array([float(thresholds.get(c, 0.5)) for c in codes], dtype=np.float64)
        pred = (mat >= thr).astype(np.int8)
    return hadm, pred, true, subjects


def reindex_to(hadm_ref, hadm, pred):
    """Put a second arm's rows in the reference admission order; None if incompatible."""
    pos = {h: i for i, h in enumerate(hadm)}
    if not set(hadm_ref).issubset(pos):
        return None
    return pred[np.array([pos[h] for h in hadm_ref])]


def run(args):
    codes = fc.load_codes(args.codes)
    cohort, label_of, subject_of = fc.load_split_labels(args.cohort, "test")

    probe_pred_path = Path(args.probe_predictions) if args.probe_predictions else \
        Path(args.probes_dir) / args.teacher_id / "predictions_test_long.parquet"
    probe_thr_path = Path(args.probes_dir) / args.teacher_id / "tuned_thresholds.json"

    # ---- reference arms -------------------------------------------------------------
    refs, missing = {}, {}
    if probe_pred_path.exists() and probe_thr_path.exists():
        refs["probes"] = load_binary(probe_pred_path, codes, label_of, subject_of,
                                     thresholds=json.loads(probe_thr_path.read_text()))
    else:
        missing["probes"] = str(probe_pred_path)
    if Path(args.student_predictions).exists():
        refs["student"] = load_binary(args.student_predictions, codes, label_of, subject_of,
                                      thresholds=json.loads(Path(args.student_thresholds).read_text()))
    else:
        missing["student"] = args.student_predictions
    if Path(args.control_predictions).exists():
        refs["control"] = load_binary(args.control_predictions, codes, label_of, subject_of,
                                      thresholds=0.5)
    else:
        missing["control"] = args.control_predictions

    if "probes" not in refs:
        raise SystemExit(f"ERROR: probe test predictions are required, not found at "
                         f"{probe_pred_path}")

    hadm_ref, _, true, subjects = refs["probes"]
    probe_prob_hadm, probe_prob = fc.load_long(probe_pred_path, codes, value="prob")
    probe_prob = np.nan_to_num(probe_prob, nan=0.0)
    pp_pos = {h: i for i, h in enumerate(probe_prob_hadm)}
    probe_prob = probe_prob[np.array([pp_pos[h] for h in hadm_ref])]

    comparator_pred = {}
    for arm, key in (("fair_probe", "probes"), ("fair_student", "control"), ("postproc", "student")):
        if key in refs:
            p = reindex_to(hadm_ref, refs[key][0], refs[key][1])
            if p is not None:
                comparator_pred[arm] = p
            else:
                missing[f"{key} (alignment)"] = "does not cover the probe admissions"

    results = {"teacher_id": args.teacher_id, "n_admissions": int(len(hadm_ref)),
               "n_patients": int(len(np.unique(subjects))), "n_bootstrap": args.n_bootstrap,
               "seed": args.seed, "attributes": {}, "missing": missing}

    boot_idx = list(fc.patient_index(subjects, args.seed, args.n_bootstrap))

    for attr in fc.ATTRS:
        g_of = fc.attr_values(cohort, attr)
        garr = np.array([g_of.get(int(h)) for h in hadm_ref], dtype=object)

        entry = {"reference": {}, "configs": {}}
        # Reference medians (constraint-independent), on the groups actually measured
        base_groups = [g for g in fc.GROUP_ORDER[attr] if (garr == g).any()]
        if attr == "language":
            base_groups = [g for g in base_groups if g != "Unknown"]
        for key in ("probes", "control", "student"):
            if key in refs:
                p = reindex_to(hadm_ref, refs[key][0], refs[key][1])
                if p is not None:
                    entry["reference"][key] = median_min_group(true, p, garr, base_groups)

        for con in fc.CONSTRAINTS:
            cfg = {}
            for arm in ARMS:
                pred, groups, src = load_arm(arm, attr, con, args, codes, hadm_ref,
                                             label_of, subject_of, probe_prob, garr)
                if pred is None:
                    cfg[arm] = {"available": False, "source": src}
                    continue
                comp = comparator_pred.get(arm)
                point = median_min_group(true, pred, garr, groups)
                rec = {"available": True, "source": src, "value": point}
                if comp is not None:
                    rec["difference"] = point - median_min_group(true, comp, garr, groups)
                    diffs = [median_min_group(true[i], pred[i], garr[i], groups)
                             - median_min_group(true[i], comp[i], garr[i], groups)
                             for i in boot_idx]
                    rec["difference_ci"] = fc.pctl_ci(diffs)
                cfg[arm] = rec
            entry["configs"][con] = cfg
            done = ", ".join(a for a in ARMS if cfg[a]["available"])
            print(f"[{attr}/{con}] arms: {done or 'none'}")
        results["attributes"][attr] = entry

    write_outputs(results, args)
    return results


def load_arm(arm, attr, con, args, codes, hadm_ref, label_of, subject_of, probe_prob, garr):
    """Returns (pred aligned to hadm_ref, groups, source string) or (None, None, reason)."""
    tag = f"{attr}_{con}"
    groups = [g for g in fc.GROUP_ORDER[attr] if (garr == g).any()]
    if attr == "language":
        groups = [g for g in groups if g != "Unknown"]

    if arm == "fair_probe":
        jp = Path(args.fair_dir) / args.teacher_id / f"thresholds_{tag}.json"
        if not jp.exists():
            return None, None, f"missing {jp}"
        payload = fc.load_thresholds_json(jp)
        g_of = {int(h): g for h, g in zip(hadm_ref, garr)}
        pred, valid = fc.apply_group_thresholds(probe_prob, hadm_ref, g_of, payload, codes)
        pred = pred.copy()
        pred[~valid] = 0
        fitted = fc.groups_present(payload, attr, garr)
        return pred, (fitted or groups), str(jp)

    if arm == "fair_student":
        pq = Path(args.fair_student_dir) / args.teacher_id / tag / "predictions_test.parquet"
        if not pq.exists():
            return None, None, f"missing {pq}"
        h, pred, _, _ = load_binary(pq, codes, label_of, subject_of, thresholds=0.5)
        return reindex_to(hadm_ref, h, pred), groups, str(pq)

    # fair_student_pathb.py writes to <out-dir>/<student-id>/, so the real layout is
    # fair_student_pathb/primary/predictions_test_<attr>_<constraint>.parquet. Try the
    # student-id level first, then a flat layout, then the teacher-id level.
    candidates = [Path(args.postproc_dir) / args.student_id / f"predictions_test_{tag}.parquet",
                  Path(args.postproc_dir) / f"predictions_test_{tag}.parquet",
                  Path(args.postproc_dir) / args.teacher_id / f"predictions_test_{tag}.parquet"]
    pq = next((p for p in candidates if p.exists()), None)
    if pq is None:
        return None, None, f"missing {candidates[0]}"
    h, pred, _, _ = load_binary(pq, codes, label_of, subject_of, thresholds=None, value="pred")
    return reindex_to(hadm_ref, h, pred), groups, str(pq)


def build_tex(r):
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Median lowest group F1 on the test split.}", r"\label{tab:mingroup-f1}",
         r"\footnotesize", r"\setlength{\tabcolsep}{6pt}",
         r"\renewcommand{\arraystretch}{0.95}",
         r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{Fair probe} & \multicolumn{2}{c}{Fair student} & "
         r"\multicolumn{2}{c}{Post-processed} \\",
         r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
         r"Constraint & Value & Difference & Value & Difference & Value & Difference \\",
         r"\midrule"]
    for i, attr in enumerate(fc.ATTRS):
        at = r["attributes"].get(attr)
        if not at:
            continue
        if i:
            L.append(r"\addlinespace")
        ref = at["reference"]
        trio = " / ".join(fc.fnum(ref.get(k)) for k in ("probes", "control", "student"))
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{fc.ATTR_LABEL[attr]}}}"
                 rf"\quad\footnotesize({trio})}} \\")
        for con in fc.CONSTRAINTS:
            cfg = at["configs"].get(con, {})
            cells = []
            for arm in ARMS:
                c = cfg.get(arm, {})
                if not c.get("available"):
                    cells += ["---", "---"]
                    continue
                cells.append(fc.fnum(c.get("value")))
                cells.append(fc.tex_ci(c.get("difference"), c.get("difference_ci"), signed=True))
            L.append(rf"\quad {fc.CONSTRAINT_LABEL[con]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\floatnote{Each cell is the median across the 50 test codes of the lowest group's "
          r"F1. The three values after each attribute are the unconstrained probes, the matched "
          r"control, and the primary student, whose values do not vary by constraint. The "
          r"difference columns are the fair probes minus the unconstrained probes, the fair "
          r"students minus the matched control, and the post-processed student minus the "
          rf"primary student, with 95\% confidence intervals from {r['n_bootstrap']:,} "
          r"patient-clustered bootstrap resamples.}",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def build_md(r):
    L = ["# Median lowest group F1 (test split)\n",
         f"n = {r['n_admissions']:,} admissions, {r['n_patients']:,} patients; "
         f"{r['n_bootstrap']:,} patient-clustered resamples, seed {r['seed']}.\n"]
    if r["missing"]:
        L.append("> Not found: " + "; ".join(f"`{k}` ({v})" for k, v in r["missing"].items()) + "\n")
    for attr in fc.ATTRS:
        at = r["attributes"].get(attr)
        if not at:
            continue
        L.append(f"## {fc.ATTR_LABEL[attr]}\n")
        ref = at["reference"]
        L.append("Reference: probes " + fc.fnum(ref.get("probes")) +
                 ", control " + fc.fnum(ref.get("control")) +
                 ", primary student " + fc.fnum(ref.get("student")) + "\n")
        L.append("| Constraint | " + " | ".join(f"{ARM_LABEL[a]} | Δ" for a in ARMS) + " |")
        L.append("|---|" + "---|" * (2 * len(ARMS)))
        for con in fc.CONSTRAINTS:
            cfg = at["configs"].get(con, {})
            cells = []
            for arm in ARMS:
                c = cfg.get(arm, {})
                if not c.get("available"):
                    cells += ["n/a", "n/a"]
                    continue
                ci = c.get("difference_ci") or [None, None]
                cells.append(fc.fnum(c.get("value")))
                cells.append(f"{fc.fnum(c.get('difference'))} "
                             f"[{fc.fnum(ci[0])}, {fc.fnum(ci[1])}]")
            L.append(f"| {fc.CONSTRAINT_LABEL[con]} | " + " | ".join(cells) + " |")
        L.append("")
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

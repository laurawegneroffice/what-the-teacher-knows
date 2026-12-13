"""Bootstrap CIs and validation-to-test generalisation for the post-processed student.
"""

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from paths import DATA_ROOT, SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

# Same attribute/constraint universe and group columns as fair_student_pathb.py
ALL_ATTRIBUTES = ["race", "insurance_group", "age_bucket", "language"]
ALL_CONSTRAINTS = ["demographic_parity", "equal_opportunity", "recall_min", "f1_diff"]
GROUP_COL = {
    "race": "race_group",
    "insurance_group": "insurance_group",
    "age_bucket": "age_bin",
    "language": "language_group",
}

# The four aggregate_test metrics we put CIs on
AGG_METRICS = ["mean_f1_original", "mean_f1_fair", "mean_disparity_original", "mean_disparity_fair"]

# Which way is "better" for each constraint's reported mean_disparity. dp/eo report a gap
# (lower is better); recall_min reports the min recall (higher is better); f1_diff ALSO reports
# min recall here because Path B's disparity() only special-cases dp/eo/recall_min and f1_diff
# falls through to min(recalls) -- so its reported number is a recall floor, not an F1 gap.
BETTER_WHEN_LOWER = {"demographic_parity", "equal_opportunity"}


def clean_nan(obj):
    if isinstance(obj, dict):
        return {k: clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_nan(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def fmt(v):
    return "  n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


def summ(point, samples):
    a = np.asarray(samples, dtype=np.float64)
    a = a[~np.isnan(a)]
    out = {"point": point}
    if len(a):
        out.update(se=float(a.std(ddof=1)), ci_lo=float(np.percentile(a, 2.5)),
                   ci_hi=float(np.percentile(a, 97.5)))
    else:
        out.update(se=None, ci_lo=None, ci_hi=None)
    return out


def f1_vec(tp, fp, fn):
    # Per-code binary F1 from summed counts; matches sklearn f1_score(zero_division=0)
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / den, 0.0)


def load_config(pred_path, cohort_hadm_to_group, attribute, group_names, code_list):
    """Build per-admission wide matrices (label / original pred / fair pred) plus a group index.

    Returns everything the bootstrap needs, already restricted to admissions whose group is in
    the kept `group_names` (Path B only wrote kept-group admissions, so this should be a no-op,
    but we assert it to catch any cohort/predictions drift).
    """
    df = pd.read_parquet(pred_path)
    for col in ("hadm_id", "code", "prob", "pred", "label"):
        if col not in df.columns:
            sys.exit(f"ERROR: {pred_path} missing column '{col}' (got {list(df.columns)})")

    prob = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=code_list)
    predw = df.pivot_table(index="hadm_id", columns="code", values="pred").reindex(columns=code_list)
    labw = df.pivot_table(index="hadm_id", columns="code", values="label").reindex(columns=code_list)

    hadm = np.array([int(h) for h in prob.index])
    prob = np.nan_to_num(prob.to_numpy(dtype=np.float64), nan=0.0)
    fair = np.nan_to_num(predw.to_numpy(dtype=np.float64), nan=0.0).astype(np.int8)
    lab = np.nan_to_num(labw.to_numpy(dtype=np.float64), nan=0.0).astype(np.int8)
    orig = (prob >= 0.5).astype(np.int8)

    gmap = cohort_hadm_to_group[attribute]
    raw_groups = np.array([gmap.get(int(h), "__missing__") for h in hadm])
    keep = np.array([g in group_names for g in raw_groups], dtype=bool)
    if not keep.all():
        bad = sorted(set(raw_groups[~keep]))
        print(f"  WARNING: dropping {int((~keep).sum())} admissions whose group is not in the "
              f"kept set {group_names}: {bad}", file=sys.stderr)
        hadm, prob, fair, lab, orig = hadm[keep], prob[keep], fair[keep], lab[keep], orig[keep]
        raw_groups = raw_groups[keep]

    # Only groups that actually show up (order follows the JSON's group_names)
    groups = [g for g in group_names if (raw_groups == g).any()]
    gindex = {g: i for i, g in enumerate(groups)}
    gcode = np.array([gindex[g] for g in raw_groups], dtype=np.int64)

    return {"hadm": hadm, "orig": orig, "fair": fair, "lab": lab,
            "gcode": gcode, "groups": groups, "n": len(hadm)}


def disparity_reduce(constraint, ppr, rec, present, npos):
    """Path B's disparity(), vectorised over codes. ppr/rec/npos are (G, C); present is (G,).

    Returns mean-over-codes disparity (codes with no usable groups are skipped), matching
    fair_student_pathb.disparity + its mean() which drops NaNs. For f1_diff we replicate Path
    B's fall-through: it reports min-recall (disparity() only special-cases dp/eo/recall_min).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if constraint == "demographic_parity":
            M = ppr.copy()
            M[~present, :] = np.nan
            per_code = np.nanmax(M, axis=0) - np.nanmin(M, axis=0)
        else:
            R = rec.copy()
            R[npos <= 0] = np.nan           # groups with no positives don't count (EO/recall)
            R[~present, :] = np.nan
            if constraint == "equal_opportunity":
                per_code = np.nanmax(R, axis=0) - np.nanmin(R, axis=0)
            else:                            # recall_min and f1_diff both -> min recall
                per_code = np.nanmin(R, axis=0)
        return float(np.nanmean(per_code)) if np.isfinite(per_code).any() else float("nan")


def compute(idx, data, constraint):
    """One pass over a resample (idx into admissions). Returns all metrics for that draw."""
    orig, fair, lab, gcode = data["orig"], data["fair"], data["lab"], data["gcode"]
    groups = data["groups"]
    G, C = len(groups), orig.shape[1]

    gb = gcode[idx]
    # per-(group, code) accumulators
    o_tp = np.zeros((G, C)); o_fp = np.zeros((G, C)); o_fn = np.zeros((G, C))
    f_tp = np.zeros((G, C)); f_fp = np.zeros((G, C)); f_fn = np.zeros((G, C))
    ppr_o = np.full((G, C), np.nan); ppr_f = np.full((G, C), np.nan)
    rec_o = np.full((G, C), np.nan); rec_f = np.full((G, C), np.nan)
    npos = np.zeros((G, C)); present = np.zeros(G, dtype=bool)

    for gi in range(G):
        sel = idx[gb == gi]
        ng = sel.shape[0]
        if ng == 0:
            continue
        present[gi] = True
        o, f, y = orig[sel], fair[sel], lab[sel]
        op, fp_ = o.sum(0).astype(np.float64), f.sum(0).astype(np.float64)   # positive-pred counts
        yp = y.sum(0).astype(np.float64)
        otp = ((o == 1) & (y == 1)).sum(0).astype(np.float64)
        ftp = ((f == 1) & (y == 1)).sum(0).astype(np.float64)
        o_tp[gi] = otp; o_fp[gi] = op - otp; o_fn[gi] = yp - otp
        f_tp[gi] = ftp; f_fp[gi] = fp_ - ftp; f_fn[gi] = yp - ftp
        npos[gi] = yp
        ppr_o[gi] = op / ng; ppr_f[gi] = fp_ / ng
        with np.errstate(invalid="ignore", divide="ignore"):
            rec_o[gi] = np.where(yp > 0, otp / yp, np.nan)
            rec_f[gi] = np.where(yp > 0, ftp / yp, np.nan)

    # aggregate mean-F1 = mean over codes of F1 pooled across groups (= all kept admissions)
    mean_f1_orig = float(f1_vec(o_tp.sum(0), o_fp.sum(0), o_fn.sum(0)).mean())
    mean_f1_fair = float(f1_vec(f_tp.sum(0), f_fp.sum(0), f_fn.sum(0)).mean())

    mean_disp_orig = disparity_reduce(constraint, ppr_o, rec_o, present, npos)
    mean_disp_fair = disparity_reduce(constraint, ppr_f, rec_f, present, npos)

    # per-group macro-F1 (mean of per-code F1 within the group), and its max-min disparity
    f1g_o = np.array([f1_vec(o_tp[gi], o_fp[gi], o_fn[gi]).mean() if present[gi] else np.nan
                      for gi in range(G)])
    f1g_f = np.array([f1_vec(f_tp[gi], f_fp[gi], f_fn[gi]).mean() if present[gi] else np.nan
                      for gi in range(G)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f1disp_o = float(np.nanmax(f1g_o) - np.nanmin(f1g_o)) if present.sum() > 1 else 0.0
        f1disp_f = float(np.nanmax(f1g_f) - np.nanmin(f1g_f)) if present.sum() > 1 else 0.0

    return {"mean_f1_original": mean_f1_orig, "mean_f1_fair": mean_f1_fair,
            "mean_disparity_original": mean_disp_orig, "mean_disparity_fair": mean_disp_fair,
            "f1_disparity_original": f1disp_o, "f1_disparity_fair": f1disp_f,
            "per_group_f1_original": f1g_o, "per_group_f1_fair": f1g_f}


def bootstrap_config(attribute, constraint, meta, data, n_boot, seed):
    groups = data["groups"]
    N = data["n"]

    point = compute(np.arange(N), data, constraint)

    # Sanity: recomputed point estimates must match Path B's aggregate_test
    agg_test = meta.get("aggregate_test") or {}
    checks = {}
    for m in AGG_METRICS:
        got, want = point[m], agg_test.get(m)
        ok = (want is None) or (math.isnan(got) and want is None) or abs(got - want) < 1e-6
        checks[m] = {"recomputed": got, "json": want, "match": bool(ok)}
        if not ok:
            print(f"  MISMATCH {m}: recomputed {got:.6f} vs json {want} "
                  f"(diff {got - (want or float('nan')):.2e})", file=sys.stderr)

    rng = np.random.default_rng(seed)
    keys = AGG_METRICS + ["f1_disparity_original", "f1_disparity_fair"]
    samples = {k: [] for k in keys}
    pg_o = {g: [] for g in groups}
    pg_f = {g: [] for g in groups}
    for b in range(n_boot):
        idx = rng.integers(0, N, N)
        r = compute(idx, data, constraint)
        for k in keys:
            samples[k].append(r[k])
        for gi, g in enumerate(groups):
            pg_o[g].append(r["per_group_f1_original"][gi])
            pg_f[g].append(r["per_group_f1_fair"][gi])
        if (b + 1) % 250 == 0:
            print(f"    {attribute}/{constraint}: {b + 1}/{n_boot} resamples", file=sys.stderr)

    out = {
        "attribute": attribute, "constraint": constraint,
        "constraint_value": meta.get("constraint_value"), "split": "test",
        "n_admissions": N, "n_codes": int(data["orig"].shape[1]),
        "groups": groups, "n_bootstrap": n_boot, "seed": seed,
        "point_check_vs_aggregate_test": checks,
        "aggregate_test_ci": {m: summ(point[m], samples[m]) for m in AGG_METRICS},
        "f1_disparity": {
            "original": summ(point["f1_disparity_original"], samples["f1_disparity_original"]),
            "fair": summ(point["f1_disparity_fair"], samples["f1_disparity_fair"]),
        },
        "per_group_f1": {g: {
            "original": summ(point["per_group_f1_original"][gi], pg_o[g]),
            "fair": summ(point["per_group_f1_fair"][gi], pg_f[g]),
        } for gi, g in enumerate(groups)},
        "generalization": generalization_row(meta, constraint),
    }
    return out


def generalization_row(meta, constraint):
    av = meta.get("aggregate_val") or {}
    at = meta.get("aggregate_test") or {}
    val_csr = av.get("constraint_satisfaction_rate")
    test_csr = at.get("constraint_satisfaction_rate")
    diff = (val_csr - test_csr) if (val_csr is not None and test_csr is not None) else None
    do, df = at.get("mean_disparity_original"), at.get("mean_disparity_fair")
    have = do is not None and df is not None
    lower_better = constraint in BETTER_WHEN_LOWER
    decreased = bool(have and df < do)                       # literal, as the task asks
    # Direction-aware: did the intervention move the reported disparity the good way on test?
    improved = bool(have and (df < do if lower_better else df > do))
    return {
        "val_constraint_satisfaction_rate": val_csr,
        "test_constraint_satisfaction_rate": test_csr,
        "csr_val_minus_test": diff,
        "test_mean_disparity_original": do,
        "test_mean_disparity_fair": df,
        "disparity_metric_direction": "lower_is_better" if lower_better else "higher_is_better",
        "disparity_decreased_on_test": decreased,
        "disparity_improved_on_test": improved,
        "val_mean_disparity_original": av.get("mean_disparity_original"),
        "val_mean_disparity_fair": av.get("mean_disparity_fair"),
    }


def write_generalization_md(rows, path):
    lines = ["# Path B val/test generalization", "",
             "Does the fairness intervention that helped on validation still hold on test? For "
             "each config: constraint satisfaction rate (CSR) on val vs test, the gap, and how "
             "the reported mean disparity moved on test (original -> fair).", "",
             "**Reading the disparity column.** The reported `mean_disparity` is constraint-"
             "specific: `demographic_parity`/`equal_opportunity` report a group gap where "
             "**lower is better** (down arrow); `recall_min` reports the minimum group recall "
             "where **higher is better** (up arrow). `f1_diff` also shows an up arrow because "
             "Path B's `disparity()` has no `f1_diff` case and falls through to `min(recall)` -- "
             "so for `f1_diff` this column is a recall floor, NOT the F1 gap the constraint "
             "targets. For the true F1-gap transfer on `f1_diff`, use the max-min F1 disparity "
             "in the per-config bootstrap JSON instead.", "",
             "A config **TRANSFERRED** if the reported disparity moved the beneficial way on "
             "test (down for dp/eo, up for recall_min/f1_diff); **FAILED** otherwise. Note a "
             "config can transfer on disparity yet still show a large CSR collapse (val >> "
             "test) -- that CSR gap is the overfitting signal the per-code constraint targets "
             "were tuned on val.", "",
             "| Config | Dir | Val CSR | Test CSR | Val - Test | Test disp orig -> fair | Decreased? | Verdict |",
             "|---|---|---|---|---|---|---|---|"]

    def pct(v):
        return "n/a" if v is None else f"{v * 100:.0f}%"

    transferred, failed = [], []
    for r in sorted(rows, key=lambda x: (x["g"]["csr_val_minus_test"] is None,
                                         -(x["g"]["csr_val_minus_test"] or 0))):
        g = r["g"]
        ok = g["disparity_improved_on_test"]
        verdict = "TRANSFERRED" if ok else "FAILED"
        (transferred if ok else failed).append(r["tag"])
        arrow = "v better" if g["disparity_metric_direction"] == "lower_is_better" else "^ better"
        disp_str = f"{fmt(g['test_mean_disparity_original'])} -> {fmt(g['test_mean_disparity_fair'])}"
        lines.append(f"| {r['tag']} | {arrow} | {pct(g['val_constraint_satisfaction_rate'])} | "
                     f"{pct(g['test_constraint_satisfaction_rate'])} | {pct(g['csr_val_minus_test'])} | "
                     f"{disp_str} | {'yes' if g['disparity_decreased_on_test'] else 'no'} | {verdict} |")

    lines += ["", f"**Transferred ({len(transferred)}/{len(rows)}):** "
              + (", ".join(transferred) or "none"),
              "", f"**Failed ({len(failed)}/{len(rows)}):** " + (", ".join(failed) or "none"), ""]
    Path(path).write_text("\n".join(lines))
    return transferred, failed


def run(args):
    codes = [c["icd_code"] for c in json.load(open(args.codes))]
    if args.max_codes:
        codes = codes[:args.max_codes]

    cohort = pd.read_parquet(args.cohort)
    hadm_to_group = {}
    for attribute, col in GROUP_COL.items():
        if col not in cohort.columns:
            sys.exit(f"cohort missing column '{col}' for attribute '{attribute}'")
        hadm_to_group[attribute] = {int(h): v for h, v in zip(cohort["hadm_id"].astype(int), cohort[col])}

    primary = Path(args.primary_dir)
    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)

    gen_rows = []
    done = 0
    for attribute in ALL_ATTRIBUTES:
        for constraint in ALL_CONSTRAINTS:
            tag = f"{attribute}_{constraint}"
            thr_path = primary / f"thresholds_{tag}.json"
            pred_path = primary / f"predictions_test_{tag}.parquet"
            if not thr_path.exists() or not pred_path.exists():
                print(f"SKIP {tag}: missing {thr_path if not thr_path.exists() else pred_path}",
                      file=sys.stderr)
                continue

            meta = json.loads(thr_path.read_text())
            group_names = list(meta.get("group_names") or [])
            t0 = time.time()
            data = load_config(pred_path, hadm_to_group, attribute, group_names, codes)
            out = bootstrap_config(attribute, constraint, meta, data, args.n_bootstrap, args.seed)
            (results / f"pathb_bootstrap_{tag}.json").write_text(json.dumps(clean_nan(out), indent=2))
            gen_rows.append({"tag": tag, "g": out["generalization"]})
            done += 1

            a = out["aggregate_test_ci"]
            fd = out["f1_disparity"]
            allok = all(c["match"] for c in out["point_check_vs_aggregate_test"].values())
            print(f"[{tag}] n={data['n']} groups={len(data['groups'])} "
                  f"point_check={'OK' if allok else 'MISMATCH'} ({time.time() - t0:.0f}s)")
            print(f"    f1_fair    {fmt(a['mean_f1_fair']['point'])} "
                  f"[{fmt(a['mean_f1_fair']['ci_lo'])}, {fmt(a['mean_f1_fair']['ci_hi'])}]   "
                  f"disp_fair {fmt(a['mean_disparity_fair']['point'])} "
                  f"[{fmt(a['mean_disparity_fair']['ci_lo'])}, {fmt(a['mean_disparity_fair']['ci_hi'])}]")
            print(f"    F1 disparity (max-min) orig {fmt(fd['original']['point'])} "
                  f"[{fmt(fd['original']['ci_lo'])}, {fmt(fd['original']['ci_hi'])}] -> "
                  f"fair {fmt(fd['fair']['point'])} "
                  f"[{fmt(fd['fair']['ci_lo'])}, {fmt(fd['fair']['ci_hi'])}]")

    md_path = results / "pathb_generalization_summary.md"
    transferred, failed = write_generalization_md(gen_rows, md_path)

    print("=" * 72)
    print(f"Done: {done} configs bootstrapped, CIs -> {results}/pathb_bootstrap_*.json")
    print(f"Generalization summary -> {md_path}")
    print(f"Transferred: {len(transferred)}  |  Failed: {len(failed)}")
    print(md_path.read_text())


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary-dir", default=SCRATCH_ROOT + "/fair_student_pathb/primary")
    ap.add_argument("--results-dir", default=DATA_ROOT + "/icd-fairness-distillation/results")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-codes", type=int, default=0)
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

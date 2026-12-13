"""Interpret the fair_probes outputs: subgroup performance, disparity, leveling up vs down.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from paths import SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

ATTRS = ["race", "insurance_group", "age_bucket", "language"]
CONSTRAINTS = ["demographic_parity", "equal_opportunity", "recall_min", "f1_diff"]
# Display ordering only -- actual group membership is read from each thresholds JSON's
# "group_names" (so anything fair_probes filtered out, e.g. language 'Unknown', stays out).
GROUP_ORDER = {
    "race": ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"],
    "insurance_group": ["Medicare", "Medicaid", "Private", "Other"],
    "age_bucket": ["18-40", "40-60", "60-80", "80+"],
    "language": ["English", "Non-English"],
}
# (subgroup metric the constraint targets, default target, mode)
TARGET = {
    "demographic_parity": ("ppr", 0.02, "max_gap"),     # positive-prediction-rate gap <= value
    "equal_opportunity": ("micro_recall", 0.02, "max_gap"),
    "recall_min": ("micro_recall", 0.5, "min_floor"),   # min group recall >= value
    "f1_diff": ("micro_f1", 0.02, "max_gap"),           # per-group F1 gap <= value
}
# Constraints whose per-code disparity is recorded correctly by fair_probes.disparity().
# f1_diff is excluded: that function has no f1_diff branch and returns a recall floor for it,
# so its per-code achievement must come from the predictions (see the module docstring).
JSON_DISPARITY_TRUSTED = {"demographic_parity", "equal_opportunity", "recall_min"}
EPS = 0.005


def age_bucket(a):
    if a < 40:
        return "18-40"
    if a < 60:
        return "40-60"
    if a < 80:
        return "60-80"
    return "80+"


def attr_values(cohort, attribute):
    if attribute == "age_bucket":
        return {int(h): age_bucket(a) for h, a in zip(cohort["hadm_id"], cohort["age_at_admission"])}
    col = {"race": "race_group", "insurance_group": "insurance_group", "language": "language_group"}[attribute]
    return {int(h): v for h, v in zip(cohort["hadm_id"].astype(int), cohort[col])}


def to_wide(df, codes, value, index=None):
    w = df.pivot_table(index="hadm_id", columns="code", values=value).reindex(columns=codes)
    if index is not None:
        w = w.reindex(index=index)
    return w


def sg_metrics(true_g, pred_g, prob_g):
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    aucs = []
    for j in range(true_g.shape[1]):
        yj = true_g[:, j]
        if yj.min() != yj.max():
            aucs.append(roc_auc_score(yj, prob_g[:, j]))
    return {
        "n_admissions": int(true_g.shape[0]),
        "prevalence": float(true_g.mean()),
        "micro_f1": float(f1_score(true_g, pred_g, average="micro", zero_division=0)),
        "micro_precision": float(precision_score(true_g, pred_g, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(true_g, pred_g, average="micro", zero_division=0)),
        "ppr": float(pred_g.mean()),
        "mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
    }


def gap(vals):
    v = [x for x in vals if x is not None and not math.isnan(x)]
    return (max(v) - min(v)) if len(v) > 1 else 0.0


def _fast_auc(prob, true):
    n = prob.shape[0]
    order = np.argsort(prob, axis=0)
    ranks = np.empty_like(order, dtype=np.float64)
    cols = np.arange(prob.shape[1])
    ranks[order, cols] = np.arange(1, n + 1)[:, None]
    pos = true == 1
    n_pos = pos.sum(0).astype(np.float64)
    n_neg = n - n_pos
    sum_pos = np.where(pos, ranks, 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auc = np.where((n_pos > 0) & (n_neg > 0), auc, np.nan)
    return float(np.nanmean(auc)) if np.isfinite(auc).any() else float("nan")


def _finite_gap(x):
    f = x[np.isfinite(x)]
    return (f.max() - f.min()) if len(f) > 1 else (0.0 if len(f) == 1 else np.nan)


PG_METR = ["micro_f1", "micro_precision", "micro_recall", "ppr"]


def attr_bootstrap(true, prob, variants, gid, G, K, n_boot, seed):
    """Paired document-level bootstrap over val admissions. `variants` maps name->{pred, valid}.
    Returns per-resample per-group metric arrays, shared per-group AUC, disparity arrays, and
    recall-floor arrays -- the same resampled idx feeds every variant so disparity DIFFERENCES
    (constraint - baseline) are paired."""
    N = true.shape[0]
    pre = {}
    for name, d in variants.items():
        pred = d["pred"]
        eff = gid >= 0
        if d.get("valid") is not None:
            eff = eff & d["valid"]
        tp = ((pred == 1) & (true == 1)).sum(1).astype(np.float64)
        fp = ((pred == 1) & (true == 0)).sum(1).astype(np.float64)
        fn = ((pred == 0) & (true == 1)).sum(1).astype(np.float64)
        npred = pred.sum(1).astype(np.float64)
        pre[name] = (tp, fp, fn, npred, np.where(eff, gid, -1))

    pg = {n: {m: np.full((n_boot, G), np.nan) for m in PG_METR} for n in variants}
    disp = {n: {m: np.full(n_boot, np.nan) for m in PG_METR + ["mean_auc"]} for n in variants}
    floor = {n: np.full(n_boot, np.nan) for n in variants}
    auc_pg = np.full((n_boot, G), np.nan)

    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        idx = rng.integers(0, N, N)
        gi_b = gid[idx]
        for gi in range(G):                       # shared per-group AUC (threshold-invariant)
            m = gi_b == gi
            if m.sum() > 1:
                auc_pg[b, gi] = _fast_auc(prob[idx][m], true[idx][m])
        aucd = _finite_gap(auc_pg[b])
        for name, (tp, fp, fn, npred, vg) in pre.items():
            gb = vg[idx]
            keep = gb >= 0
            g2 = gb[keep]
            cnt = np.bincount(g2, minlength=G).astype(np.float64)
            TP = np.bincount(g2, weights=tp[idx][keep], minlength=G)
            FP = np.bincount(g2, weights=fp[idx][keep], minlength=G)
            FN = np.bincount(g2, weights=fn[idx][keep], minlength=G)
            NP = np.bincount(g2, weights=npred[idx][keep], minlength=G)
            with np.errstate(invalid="ignore", divide="ignore"):
                micro = np.where(2 * TP + FP + FN > 0, 2 * TP / (2 * TP + FP + FN), np.nan)
                prec = np.where(TP + FP > 0, TP / (TP + FP), np.nan)
                rec = np.where(TP + FN > 0, TP / (TP + FN), np.nan)
                ppr = np.where(cnt > 0, NP / (cnt * K), np.nan)
            for arr in (micro, prec, rec, ppr):
                arr[cnt == 0] = np.nan
            pg[name]["micro_f1"][b] = micro
            pg[name]["micro_precision"][b] = prec
            pg[name]["micro_recall"][b] = rec
            pg[name]["ppr"][b] = ppr
            disp[name]["micro_f1"][b] = _finite_gap(micro)
            disp[name]["micro_precision"][b] = _finite_gap(prec)
            disp[name]["micro_recall"][b] = _finite_gap(rec)
            disp[name]["ppr"][b] = _finite_gap(ppr)
            disp[name]["mean_auc"][b] = aucd
            rf = rec[np.isfinite(rec)]
            floor[name][b] = rf.min() if len(rf) else np.nan
    return pg, auc_pg, disp, floor


def _pctl(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


def main():
    from sklearn.metrics import f1_score

    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--fair-dir", default=SCRATCH_ROOT + "/fair_probes_linear_L2",
                    help="fair_probes output root (default: the linear-L2 run behind the reported "
                         "results; the older MLP-probe run is at ${SCRATCH_ROOT}/fair_probes)")
    ap.add_argument("--probes-dir", default=SCRATCH_ROOT + "/probes_sklearn_linear_L2",
                    help="probe root the fair thresholds were fitted on; must match --fair-dir "
                         "(default: the linear-L2 probes behind the reported results)")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--min-pos", type=int, default=10)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--single-threshold-dir", default="",
                    help="default: <fair-dir>/<teacher-id>/single_threshold (from fair_probes_singlethresh)")
    ap.add_argument("--multi-threshold-dir", default="",
                    help="default: <fair-dir>/<teacher-id>/multi_threshold")
    args = ap.parse_args()

    codes = [c["icd_code"] for c in json.load(open(args.codes))]
    K = len(codes)
    fair_dir = Path(args.fair_dir) / args.teacher_id
    probe_dir = Path(args.probes_dir) / args.teacher_id

    base_path = probe_dir / "predictions_val.parquet"
    if not base_path.exists():
        sys.exit(f"ERROR: baseline predictions not found at {base_path}")
    base_df = pd.read_parquet(base_path)
    prob_w = to_wide(base_df, codes, "prob")
    hadm = [int(h) for h in prob_w.index]

    cohort = pd.read_parquet(args.cohort)
    val = cohort[cohort["split"] == "val"]
    label_of = {int(h): np.array(v, dtype=np.int8) for h, v in zip(val["hadm_id"], val["label_vector"])}
    hadm = [h for h in hadm if h in label_of]                 # keep val admissions only
    prob_w = prob_w.reindex(index=hadm)
    prob = np.nan_to_num(prob_w.to_numpy(np.float64), nan=0.0)
    true = np.array([label_of[h] for h in hadm], dtype=np.int8)

    thr_path = probe_dir / "tuned_thresholds.json"
    if thr_path.exists():
        tuned = json.loads(thr_path.read_text())
    else:
        tuned = {}
        print(f"WARNING: {thr_path} missing; baseline uses 0.5", file=sys.stderr)
    thr_vec = np.array([float(tuned.get(c, 0.5)) for c in codes], dtype=np.float64)
    base_pred = (prob >= thr_vec).astype(int)

    # Discover available constraint prediction sets + their JSONs
    avail, missing, con_pred, con_json = {a: [] for a in ATTRS}, [], {}, {}
    for a in ATTRS:
        for con in CONSTRAINTS:
            pq = fair_dir / f"predictions_val_{a}_{con}.parquet"
            if not pq.exists():
                missing.append(f"{a}/{con}")
                continue
            pw = to_wide(pd.read_parquet(pq), codes, "pred", index=hadm)
            con_pred[(a, con)] = pw.to_numpy(np.float64)       # NaN where a hadm is absent
            avail[a].append(con)
            jp = fair_dir / f"thresholds_{a}_{con}.json"
            if jp.exists():
                con_json[(a, con)] = json.loads(jp.read_text())

    # The subgroups fair_probes actually kept, straight from the thresholds JSON (consistent
    # across constraints for a given attribute, so the first available one is enough). This is
    # what makes filtering data-driven: change --min-group-size upstream and this follows.
    json_groups = {}
    for a in ATTRS:
        for con in CONSTRAINTS:
            if (a, con) in con_json and con_json[(a, con)].get("group_names"):
                json_groups[a] = con_json[(a, con)]["group_names"]
                break

    results = {"teacher_id": args.teacher_id, "n_val": len(hadm), "n_codes": K,
               "n_bootstrap": args.n_bootstrap, "seed": args.seed,
               "available": {a: avail[a] for a in ATTRS}, "missing": missing,
               "attributes": {}}

    for a in ATTRS:
        g_of = attr_values(cohort, a)
        garr = np.array([g_of[h] for h in hadm])
        allowed = json_groups.get(a)
        if allowed is not None:
            # Data-driven membership from the JSON, ordered by GROUP_ORDER for display
            order = [g for g in GROUP_ORDER[a] if g in allowed] + \
                    [g for g in allowed if g not in GROUP_ORDER[a]]
            groups = [g for g in order if (garr == g).any()]
        else:
            # No thresholds JSON for this attribute yet -> fall back to display order over what's present
            groups = [g for g in GROUP_ORDER[a] if (garr == g).any()]
            groups += [g for g in pd.unique(garr) if g not in groups]

        def perf_for(pred_mat, valid=None):
            out = {}
            for g in groups:
                m = garr == g
                if valid is not None:
                    m = m & valid
                if not m.any():
                    continue
                out[g] = sg_metrics(true[m], pred_mat[m].astype(int), prob[m])
            return out

        base_perf = perf_for(base_pred)
        # AUC is threshold-invariant -> it's the same in every variant; keep it on baseline only
        variants = {"baseline": base_perf}
        con_variants = {}          # pred + valid per constraint, for the bootstrap
        summaries = {}

        # Restrict the baseline overall to kept groups so it's apples-to-apples with each
        # constraint's overall (those are computed on `valid`, which excludes filtered-out
        # groups). Only bites for attributes with a dropped group (e.g. language 'Unknown').
        base_mask = np.isin(garr, groups)
        overall_base_micro = float(f1_score(true[base_mask], base_pred[base_mask], average="micro", zero_division=0))
        overall_base_macro = float(f1_score(true[base_mask], base_pred[base_mask], average="macro", zero_division=0))

        # ---- per-code per-group F1, computed once ----
        # Feeds two things: the f1_diff achievement rate (which cannot come from the JSON, see
        # the module docstring) and the top-disparity table below. Computing it here rather
        # than twice keeps the two consistent by construction.
        pc_entries = []                       # code order, not yet sorted
        pc_f1_gap = {con: [] for con in avail[a]}
        for j, code in enumerate(codes):
            f1g = {}
            for g in groups:
                m = garr == g
                if m.any():
                    f1g[g] = float(f1_score(true[m, j], base_pred[m, j], zero_division=0))
            entry = {"code": code, "baseline_f1_disparity": gap(f1g.values()), "by_constraint": {}}
            for con in avail[a]:
                pm = con_pred[(a, con)]
                valid_j = ~np.isnan(pm).any(axis=1)
                cp = np.where(np.isnan(pm), 0, pm).astype(int)
                cf = {}
                for g in groups:
                    m = (garr == g) & valid_j
                    if m.any():
                        cf[g] = float(f1_score(true[m, j], cp[m, j], zero_division=0))
                g_con = gap(cf.values())
                entry["by_constraint"][con] = g_con
                pc_f1_gap[con].append(g_con)
            entry["groups"] = {g: {"n": int((garr == g).sum()),
                                   "n_pos": int(true[(garr == g), j].sum()),
                                   "reliable": bool(true[(garr == g), j].sum() >= args.min_pos)}
                               for g in groups if (garr == g).any()}
            pc_entries.append(entry)

        for con in avail[a]:
            pm = con_pred[(a, con)]
            valid = ~np.isnan(pm).any(axis=1)
            cpred = np.where(np.isnan(pm), 0, pm).astype(int)
            cperf = perf_for(cpred, valid)
            variants[con] = cperf
            con_variants[con] = {"pred": cpred, "valid": valid}

            tmetric, _, mode = TARGET[con]
            tval = float(con_json.get((a, con), {}).get("constraint_value", TARGET[con][1]))

            base_t = {g: base_perf[g][tmetric] for g in cperf if g in base_perf}
            con_t = {g: cperf[g][tmetric] for g in cperf}
            if mode == "max_gap":
                primary_base, primary_after = gap(base_t.values()), gap(con_t.values())
                achieved = primary_after <= tval
            else:  # min_floor
                primary_base = min(base_t.values()) if base_t else float("nan")
                primary_after = min(con_t.values()) if con_t else float("nan")
                achieved = bool(primary_after >= tval)

            # Leveling: track the baseline worst-/best-F1 group through the intervention
            base_f1 = {g: base_perf[g]["micro_f1"] for g in cperf if g in base_perf}
            con_f1 = {g: cperf[g]["micro_f1"] for g in cperf}
            worst_g = min(base_f1, key=base_f1.get)
            best_g = max(base_f1, key=base_f1.get)
            d_worst = con_f1[worst_g] - base_f1[worst_g]
            d_best = con_f1[best_g] - base_f1[best_g]
            f1_disp_base, f1_disp_after = gap(base_f1.values()), gap(con_f1.values())
            if f1_disp_after < f1_disp_base - EPS:
                if d_worst > EPS:
                    verdict = "LEVELED UP — worst-off group improved"
                elif d_best < -EPS:
                    verdict = "LEVELED DOWN — disparity cut by lowering the best group"
                else:
                    verdict = "disparity reduced — small/mixed group changes"
            elif f1_disp_after > f1_disp_base + EPS:
                verdict = "disparity INCREASED"
            else:
                verdict = "disparity ~unchanged"

            con_micro = float(f1_score(true[valid], cpred[valid], average="micro", zero_division=0))
            con_macro = float(f1_score(true[valid], cpred[valid], average="macro", zero_division=0))

            # Per-code target achievement.
            #
            # For DP / EO / recall_min the constraint's JSON already stores the right per-code
            # quantity (gap or floor), so that stays the reported number. For f1_diff it does
            # NOT -- fair_probes.disparity() has no f1_diff branch and records a recall floor
            # -- so the reported rate comes from the per-group F1 gaps recomputed above. The
            # recomputed rate is reported for every constraint so the two can be compared.
            ach_rate = ach_rate_json = n_fail = None

            gaps_pc = [g for g in pc_f1_gap[con] if g is not None and not math.isnan(g)]
            ach_rate_recomputed = (float(np.mean([g <= tval for g in gaps_pc]))
                                   if gaps_pc and con == "f1_diff" else None)

            if (a, con) in con_json:
                pc = con_json[(a, con)]["per_code"]
                disps = [v["fair"]["disparity"] for v in pc.values()
                         if v["fair"]["disparity"] is not None and not (isinstance(v["fair"]["disparity"], float)
                         and math.isnan(v["fair"]["disparity"]))]
                if disps and con in JSON_DISPARITY_TRUSTED:
                    if mode == "max_gap":
                        ach_rate_json = float(np.mean([d <= tval for d in disps]))
                    else:
                        ach_rate_json = float(np.mean([d >= tval for d in disps]))
                n_fail = con_json[(a, con)]["aggregate"].get("n_fit_failed")

            ach_rate = ach_rate_json if con in JSON_DISPARITY_TRUSTED else ach_rate_recomputed

            summaries[con] = {
                "target_metric": tmetric, "target_value": tval, "target_mode": mode,
                "primary_disparity_baseline": primary_base, "primary_disparity_after": primary_after,
                "primary_disparity_reduction_pp": (primary_base - primary_after) if mode == "max_gap"
                    else (primary_after - primary_base),
                "achieved_target": bool(achieved),
                "overall_micro_f1_baseline": overall_base_micro, "overall_micro_f1_after": con_micro,
                "overall_macro_f1_baseline": overall_base_macro, "overall_macro_f1_after": con_macro,
                "delta_overall_micro_f1": con_micro - overall_base_micro,
                "delta_overall_macro_f1": con_macro - overall_base_macro,
                "worst_f1_group": worst_g, "best_f1_group": best_g,
                "delta_worst_group_f1": d_worst, "delta_best_group_f1": d_best,
                "f1_disparity_baseline": f1_disp_base, "f1_disparity_after": f1_disp_after,
                "leveling_verdict": verdict,
                "per_code_target_achievement_rate": ach_rate,
                "per_code_target_achievement_rate_source":
                    "thresholds JSON" if con in JSON_DISPARITY_TRUSTED else "recomputed from predictions",
                "per_code_f1_gap_achievement_rate": ach_rate_recomputed,
                "n_fit_failed": n_fail,
                "n_admissions_scored": int(valid.sum()),
            }

        # Disparity table across the metrics we report
        metrics = ["micro_f1", "micro_precision", "micro_recall", "ppr", "mean_auc"]
        disparities = {}
        for mk in metrics:
            row = {"baseline": gap([base_perf[g][mk] for g in base_perf])}
            for con in avail[a]:
                row[con] = gap([variants[con][g][mk] for g in variants[con]])
                row[f"{con}_reduction_pp"] = row["baseline"] - row[con]
            disparities[mk] = row

        # ---- bootstrap CIs for subgroup metrics + disparities (paired over admissions) ----
        gid = np.array([groups.index(g) if g in groups else -1 for g in garr], dtype=np.int64)
        boot_variants = {"baseline": {"pred": base_pred, "valid": None}}
        for con in avail[a]:
            boot_variants[con] = con_variants[con]
        pg_s, auc_s, disp_s, floor_s = attr_bootstrap(
            true, prob, boot_variants, gid, len(groups), K, args.n_bootstrap, args.seed)

        subgroup_ci = {}
        for name in boot_variants:
            subgroup_ci[name] = {}
            for gi, g in enumerate(groups):
                cell = {mk: _pctl(pg_s[name][mk][:, gi]) for mk in PG_METR}
                cell["mean_auc"] = _pctl(auc_s[:, gi])          # AUC is shared across variants
                subgroup_ci[name][g] = cell
        disparity_ci = {name: {mk: _pctl(disp_s[name][mk]) for mk in PG_METR + ["mean_auc"]}
                        for name in boot_variants}

        # Significance of the constraint's target-disparity CHANGE vs baseline (paired diff CI ∌ 0)
        significance = {}
        for con in avail[a]:
            _, _, mode = TARGET[con]
            if mode == "min_floor":
                diff = floor_s[con] - floor_s["baseline"]
            else:
                # Each gap constraint is tested on the quantity it actually targets:
                # DP on the positive-prediction rate, EO on recall, f1_diff on F1.
                dmetric = {"demographic_parity": "ppr",
                           "equal_opportunity": "micro_recall",
                           "f1_diff": "micro_f1"}[con]
                diff = disp_s[con][dmetric] - disp_s["baseline"][dmetric]
            lo, hi = _pctl(diff)
            sig = bool(lo is not None and not (lo <= 0.0 <= hi))
            diff_point = summaries[con]["primary_disparity_after"] - summaries[con]["primary_disparity_baseline"]
            significance[con] = {"target_metric": summaries[con]["target_metric"], "mode": mode,
                                 "disparity_change_point": diff_point, "disparity_diff_ci": [lo, hi],
                                 "significant": sig}
            summaries[con]["disparity_change_significant"] = sig
            summaries[con]["disparity_diff_ci"] = [lo, hi]

        # Top-10 codes by baseline per-group F1 disparity, from the per-code pass above
        per_code_disp = sorted(pc_entries, key=lambda e: e["baseline_f1_disparity"], reverse=True)

        results["attributes"][a] = {
            "groups": groups,
            "subgroup_performance": variants,
            "subgroup_ci": subgroup_ci,
            "disparities": disparities,
            "disparity_ci": disparity_ci,
            "significance": significance,
            "constraint_summaries": summaries,
            "top_disparity_codes": per_code_disp[:10],
        }
        done = ", ".join(avail[a]) or "none"
        print(f"[{a}] groups={len(groups)}  constraints analyzed: {done}", file=sys.stderr)

    # Single- vs multi-threshold baseline control: does per-group thresholding add utility?
    single_dir = args.single_threshold_dir or (fair_dir / "single_threshold")
    multi_dir = args.multi_threshold_dir or (fair_dir / "multi_threshold")
    results["threshold_baseline_comparison"] = threshold_baseline_comparison(single_dir, multi_dir, codes)
    print(f"single-vs-multi threshold: {results['threshold_baseline_comparison']['verdict']}", file=sys.stderr)

    out_json = Path(args.out_json) if args.out_json else REPO / "results" / f"fairness_analysis_{args.teacher_id}.json"
    out_md = Path(args.out_md) if args.out_md else REPO / "results" / f"fairness_analysis_{args.teacher_id}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(clean(results), indent=2))
    out_md.write_text(build_md(results))

    print("=" * 64)
    for a in ATTRS:
        for con, s in results["attributes"].get(a, {}).get("constraint_summaries", {}).items():
            print(f"  {a}/{con}: {s['leveling_verdict']}  "
                  f"(Δmacro-F1 {s['delta_overall_macro_f1']:+.3f}, target {'MET' if s['achieved_target'] else 'missed'})")
    if missing:
        print(f"  missing: {', '.join(missing)}")
    print(f"\nWrote {out_json}\n      {out_md}")


def threshold_baseline_comparison(single_dir, multi_dir, codes):
    """Per-config val micro/macro-F1 for the single- vs multi-threshold baselines + delta.
    Control: does per-code x per-group thresholding (multi) beat one global threshold (single)?"""
    from sklearn.metrics import f1_score

    def mm(d, tag):
        pq = Path(d) / f"predictions_val_{tag}.parquet"
        if not pq.exists():
            return None
        df = pd.read_parquet(pq)
        P = df.pivot_table(index="hadm_id", columns="code", values="pred").reindex(columns=codes)
        Y = df.pivot_table(index="hadm_id", columns="code", values="label").reindex(columns=codes)
        Pm = np.nan_to_num(P.to_numpy(), nan=0).astype(int)
        Ym = np.nan_to_num(Y.to_numpy(), nan=0).astype(int)
        return {"micro_f1": float(f1_score(Ym, Pm, average="micro", zero_division=0)),
                "macro_f1": float(f1_score(Ym, Pm, average="macro", zero_division=0)),
                "n": int(Pm.shape[0])}

    rows = []
    for a in ATTRS:
        for con in CONSTRAINTS:
            tag = f"{a}_{con}"
            s, m = mm(single_dir, tag), mm(multi_dir, tag)
            if s is None or m is None:
                rows.append({"attribute": a, "constraint": con, "available": False})
                continue
            rows.append({"attribute": a, "constraint": con, "available": True,
                         "single_micro_f1": s["micro_f1"], "multi_micro_f1": m["micro_f1"],
                         "delta_micro_f1": m["micro_f1"] - s["micro_f1"],
                         "single_macro_f1": s["macro_f1"], "multi_macro_f1": m["macro_f1"],
                         "delta_macro_f1": m["macro_f1"] - s["macro_f1"],
                         "meaningful": bool(m["micro_f1"] - s["micro_f1"] >= 0.01)})
    avail = [r for r in rows if r.get("available")]
    mean_delta = float(np.mean([r["delta_micro_f1"] for r in avail])) if avail else float("nan")
    if not avail:
        verdict = "n/a (single-/multi-threshold baseline predictions not found)"
    elif mean_delta >= 0.01:
        verdict = ("MEANINGFUL — multi-threshold improves micro-F1 over single-threshold by "
                   f"{mean_delta:+.3f} on average, so per-group thresholding is justified.")
    else:
        verdict = ("MINIMAL — multi-threshold beats single-threshold by only "
                   f"{mean_delta:+.3f} micro-F1 on average; the single-threshold baseline is the "
                   "honest reference and multi-threshold adds no real utility.")
    return {"single_dir": str(single_dir), "multi_dir": str(multi_dir), "rows": rows,
            "n_configs": len(avail), "mean_delta_micro_f1": mean_delta, "verdict": verdict}


def fnum(x, p=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"


def ci_cell(point, ci, p=3):
    if point is None or (isinstance(point, float) and math.isnan(point)):
        return "n/a"
    if not ci or ci[0] is None:
        return f"{point:.{p}f}"
    return f"{point:.{p}f} [{ci[0]:.{p}f}, {ci[1]:.{p}f}]"


def build_md(r):
    L = []
    A = L.append
    A(f"# Fairness analysis — {r['teacher_id']}\n")
    A(f"Validation set, n = {r['n_val']:,}, {r['n_codes']} codes. Baseline = raw probes at "
      "their per-code tuned thresholds; each constraint = its OxonFair-thresholded predictions.\n")
    A("> Subgroup F1/precision/recall are **micro** (pooled over codes within the group). "
      "**AUC is threshold-invariant** (fair post-processing only moves the operating point), so the "
      "same value appears in every variant's table by construction — a built-in sanity anchor.\n")
    if r["missing"]:
        A(f"> ⚠️ Missing (incomplete run): {', '.join(r['missing'])}.\n")

    # Significance summary
    A("## Significance summary — disparity change vs baseline\n")
    A(f"Paired document-level bootstrap ({r.get('n_bootstrap', 1000):,} resamples, seed "
      f"{r.get('seed', 42)}). A constraint's disparity change is **significant** iff the 95% CI of "
      "the paired (constraint − baseline) target-disparity difference excludes 0.\n")
    A("| Attribute | Constraint | target | disparity change (Δ) | 95% CI | significant? |")
    A("|---|---|---|---:|:--:|:--:|")
    any_sig = False
    for a in ATTRS:
        at = r["attributes"].get(a)
        if not at:
            continue
        for con, s in at.get("significance", {}).items():
            ci = s["disparity_diff_ci"]
            cis = f"[{fnum(ci[0])}, {fnum(ci[1])}]" if ci and ci[0] is not None else "n/a"
            any_sig = any_sig or s["significant"]
            A(f"| {a} | {con} | {s['target_metric']} | {s['disparity_change_point']:+.3f} | {cis} | "
              + ("**yes**" if s["significant"] else "no") + " |")
    if not any_sig:
        A("\n_No constraint shows a statistically significant disparity change vs baseline._")
    A("")

    # Single vs multi-threshold baseline control
    tbc = r.get("threshold_baseline_comparison")
    if tbc:
        A("## Single vs multi-threshold comparison\n")
        A("Control: a single F1-optimal threshold per code vs one per code × per group "
          "(both plain F1 tuning, no fairness). If multi-threshold barely beats single-threshold, "
          "the per-group thresholding OxonFair relies on adds no utility on its own.\n")
        A(f"**Verdict: {tbc['verdict']}**\n")
        A("| Attribute | Constraint | single micro-F1 | multi micro-F1 | Δ micro-F1 | "
          "single macro-F1 | multi macro-F1 | Δ macro-F1 | meaningful? |")
        A("|---|---|---:|---:|---:|---:|---:|---:|:--:|")
        for row in tbc["rows"]:
            if not row.get("available"):
                A(f"| {row['attribute']} | {row['constraint']} | " + " | ".join(["n/a"] * 6) + " | — |")
                continue
            A(f"| {row['attribute']} | {row['constraint']} | {fnum(row['single_micro_f1'])} | "
              f"{fnum(row['multi_micro_f1'])} | {row['delta_micro_f1']:+.3f} | "
              f"{fnum(row['single_macro_f1'])} | {fnum(row['multi_macro_f1'])} | "
              f"{row['delta_macro_f1']:+.3f} | {'yes' if row['meaningful'] else 'no'} |")
        A(f"\n_Mean Δ micro-F1 (multi − single) over {tbc['n_configs']} configs: "
          f"{fnum(tbc['mean_delta_micro_f1'])}. Meaningful ⇔ Δ ≥ 0.01._\n")

    NICE = {"race": "Race", "insurance_group": "Insurance", "age_bucket": "Age",
            "language": "Language"}
    for a in ATTRS:
        if a not in r["attributes"]:
            continue
        at = r["attributes"][a]
        A(f"## {NICE[a]}\n")

        # 1. subgroup performance per variant (cells are point [95% CI])
        for variant, perf in at["subgroup_performance"].items():
            A(f"### Subgroup performance — {variant}\n")
            A("| Group | n | prevalence | micro-F1 | precision | recall | PPR | mean AUC |")
            A("|---|---:|---:|---:|---:|---:|---:|---:|")
            sgci = at.get("subgroup_ci", {}).get(variant, {})
            for g in at["groups"]:
                if g not in perf:
                    continue
                m, c = perf[g], sgci.get(g, {})
                A(f"| {g} | {m['n_admissions']:,} | {fnum(m['prevalence'])} | "
                  f"{ci_cell(m['micro_f1'], c.get('micro_f1'))} | "
                  f"{ci_cell(m['micro_precision'], c.get('micro_precision'))} | "
                  f"{ci_cell(m['micro_recall'], c.get('micro_recall'))} | "
                  f"{ci_cell(m['ppr'], c.get('ppr'))} | {ci_cell(m['mean_auc'], c.get('mean_auc'))} |")
            A("")

        # 2. disparity table (point [95% CI]; constraint cells add reduction vs baseline)
        A("### Disparity (max−min across groups)\n")
        cons = at["constraint_summaries"].keys()
        dci = at.get("disparity_ci", {})
        A("| Metric | Baseline | " + " | ".join(cons) + " |")
        A("|---|---:|" + "---:|" * len(list(cons)))
        for mk, row in at["disparities"].items():
            cells = [ci_cell(row["baseline"], dci.get("baseline", {}).get(mk))]
            for con in at["constraint_summaries"]:
                cells.append(f"{ci_cell(row[con], dci.get(con, {}).get(mk))} "
                             f"({row[f'{con}_reduction_pp']:+.3f})")
            A(f"| {mk} | " + " | ".join(cells) + " |")
        A("\n_Cells are disparity point [95% CI]; constraint cells add (reduction vs baseline in pp)._\n")

        # 3. accuracy–fairness trade-off + leveling verdict
        A("### Accuracy–fairness trade-off\n")
        A("| Constraint | target | met? | disparity (base→after) | Δworst-grp F1 | Δbest-grp F1 | "
          "Δmicro-F1 | Δmacro-F1 | verdict |")
        A("|---|---|:--:|---|---:|---:|---:|---:|---|")
        for con, s in at["constraint_summaries"].items():
            tgt = (f"gap≤{s['target_value']}" if s["target_mode"] == "max_gap"
                   else f"min {s['target_metric'].replace('micro_','')}≥{s['target_value']}")
            A(f"| {con} | {tgt} | {'✅' if s['achieved_target'] else '❌'} | "
              f"{fnum(s['primary_disparity_baseline'])}→{fnum(s['primary_disparity_after'])} | "
              f"{s['delta_worst_group_f1']:+.3f} | {s['delta_best_group_f1']:+.3f} | "
              f"{s['delta_overall_micro_f1']:+.3f} | {s['delta_overall_macro_f1']:+.3f} | "
              f"{s['leveling_verdict']} |")
        A("")
        for con, s in at["constraint_summaries"].items():
            if s["per_code_target_achievement_rate"] is not None:
                src = s.get("per_code_target_achievement_rate_source", "")
                note = " _(recomputed from predictions — the stored disparity is a recall " \
                       "floor for this constraint)_" if src == "recomputed from predictions" else ""
                A(f"- _{con}_: {s['per_code_target_achievement_rate']*100:.0f}% of codes met the "
                  f"per-code target; {s['n_fit_failed']} probe fits fell back to baseline.{note}")
        A("")

        # 4. top disparity codes
        A("### Top-10 codes by baseline F1 disparity\n")
        cons_list = list(at["constraint_summaries"].keys())
        A("| Code | Baseline disp | " + " | ".join(cons_list)
          + " | smallest group (n_pos) |")
        A("|---|---:|" + "---:|" * len(cons_list) + "---|")
        for e in at["top_disparity_codes"]:
            small = min(e["groups"].items(), key=lambda kv: kv[1]["n_pos"])
            flag = " ⚠️" if not small[1]["reliable"] else ""
            cells = [fnum(e["baseline_f1_disparity"])] + [fnum(e["by_constraint"].get(c)) for c in cons_list]
            A(f"| {e['code']} | " + " | ".join(cells)
              + f" | {small[0]} ({small[1]['n_pos']}){flag} |")
        A("\n_⚠️ = smallest group's positives below the reliability threshold; its per-group "
          "threshold (and disparity) is noisy._\n")
    return "\n".join(L)


if __name__ == "__main__":
    main()
    main()

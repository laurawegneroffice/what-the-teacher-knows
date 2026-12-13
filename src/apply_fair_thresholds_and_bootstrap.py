"""Apply a fair_probes per-group threshold set to a split, with bootstrap CIs + disparities.

Takes raw probe probabilities for a split, applies the per-(code, group) thresholds from a
fair_probes thresholds JSON (using each admission's protected-group membership), and reports
aggregate metrics, per-subgroup metrics, and per-group F1 disparities -- all with 95%
document-level bootstrap CIs (disparities via a PAIRED bootstrap: the same resampled
admissions are used for every group, so the disparity CI accounts for the shared draw).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_pipeline as ev

REPO = Path(__file__).resolve().parent.parent
COHORT = REPO / "data" / "processed" / "cohort_split.parquet"
CODES = REPO / "data" / "codes_top50.json"


def age_bucket(a):
    return "18-40" if a < 40 else "40-60" if a < 60 else "60-80" if a < 80 else "80+"


def attr_values(cohort, attribute):
    if attribute == "age_bucket":
        return {int(h): age_bucket(a) for h, a in zip(cohort["hadm_id"], cohort["age_at_admission"])}
    col = {"race": "race_group", "insurance_group": "insurance_group", "language": "language_group"}[attribute]
    return {int(h): v for h, v in zip(cohort["hadm_id"].astype(int), cohort[col])}


def fast_auc(prob_s, true_s):
    if prob_s is None or prob_s.shape[0] == 0:
        return float("nan")
    n = prob_s.shape[0]
    order = np.argsort(prob_s, axis=0)
    ranks = np.empty_like(order, dtype=np.float64)
    cols = np.arange(prob_s.shape[1])
    ranks[order, cols] = np.arange(1, n + 1)[:, None]
    pos = true_s == 1
    n_pos = pos.sum(0).astype(np.float64)
    n_neg = n - n_pos
    sum_pos = np.where(pos, ranks, 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auc = np.where((n_pos > 0) & (n_neg > 0), auc, np.nan)
    return float(np.nanmean(auc)) if np.isfinite(auc).any() else float("nan")


def micro_prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return f1, p, r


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


def run(args):
    from sklearn.metrics import f1_score, roc_auc_score

    codes = [c["icd_code"] for c in json.load(open(args.codes))]
    C = len(codes)

    thr_meta = json.loads(Path(args.thresholds).read_text())
    attribute = thr_meta["attribute"]
    group_names = list(thr_meta["group_names"])
    per_code_thr = thr_meta["per_code"]
    min_pos = thr_meta.get("min_pos_for_reliable", 10)

    pred_path = Path(args.fair_predictions)
    if not pred_path.exists():
        sys.exit(f"ERROR: predictions not found at {pred_path}\n"
                 "For the TEST split you need raw probe test probabilities, which train_probes "
                 "does not currently produce (it saves only train/val). Generate "
                 "probes/<tid>/predictions_test.parquet first (separate fix).")
    df = pd.read_parquet(pred_path)
    has_prob = "prob" in df.columns
    value = "prob" if has_prob else ("pred" if "pred" in df.columns else None)
    if value is None:
        sys.exit("ERROR: predictions parquet needs a 'prob' (preferred) or 'pred' column")
    if not has_prob:
        print("WARNING: no 'prob' column -- using binary 'pred' directly; AUC/P@k unavailable, "
              "and per-group thresholds are NOT re-applied (the file's decisions are used as-is).",
              file=sys.stderr)

    wide = df.pivot_table(index="hadm_id", columns="code", values=value).reindex(columns=codes)
    hadm = [int(h) for h in wide.index]

    cohort = pd.read_parquet(args.cohort)
    frame = cohort[cohort["split"] == args.split]
    label_of = {int(h): np.array(v, dtype=np.int8) for h, v in zip(frame["hadm_id"], frame["label_vector"])}
    g_of = attr_values(cohort, attribute)

    keep = [i for i, h in enumerate(hadm) if h in label_of]
    if len(keep) < len(hadm):
        print(f"WARNING: {len(hadm)-len(keep)} predicted hadm_ids not in split '{args.split}', dropping",
              file=sys.stderr)
    hadm = [hadm[i] for i in keep]
    mat = wide.to_numpy(dtype=np.float64)[keep]
    true = np.array([label_of[h] for h in hadm], dtype=np.int8)
    garr = np.array([g_of[h] for h in hadm])
    N = true.shape[0]

    # Respect the subgroups fair_probes kept (its group_names): drop admissions in any
    # filtered-out group (e.g. language 'Unknown'), which has no thresholds to apply anyway
    allowed = set(group_names)
    keep_g = np.array([g in allowed for g in garr], dtype=bool)
    if not keep_g.all():
        print(f"WARNING: dropping {int((~keep_g).sum())} admissions in subgroups filtered out "
              f"upstream by fair_probes {sorted(set(garr[~keep_g]))} (not in thresholds JSON group_names)",
              file=sys.stderr)
        hadm = [h for h, k in zip(hadm, keep_g) if k]
        mat, true, garr = mat[keep_g], true[keep_g], garr[keep_g]
        N = true.shape[0]

    groups = [g for g in group_names if (garr == g).any()]

    if has_prob:
        prob = np.nan_to_num(mat, nan=0.0)
        # per-(group,code) threshold matrix; unknown group -> 0.5
        thr_mat = np.full((len(groups), C), 0.5, dtype=np.float64)
        for gi, g in enumerate(groups):
            for j, c in enumerate(codes):
                t = per_code_thr.get(c, {}).get("thresholds", {}).get(g, {}).get("threshold_prob")
                if t is not None and not (isinstance(t, float) and math.isnan(t)):
                    thr_mat[gi, j] = t
        gidx = np.array([groups.index(g) for g in garr])
        pred = (prob >= thr_mat[gidx]).astype(int)
    else:
        prob = None
        pred = np.nan_to_num(mat, nan=0.0).astype(int)

    # ---- precompute per-admission contributions ----
    tp = ((pred == 1) & (true == 1)).sum(1).astype(np.float64)
    fp = ((pred == 1) & (true == 0)).sum(1).astype(np.float64)
    fn = ((pred == 0) & (true == 1)).sum(1).astype(np.float64)
    TPm = ((pred == 1) & (true == 1)).astype(np.float64)
    FPm = ((pred == 1) & (true == 0)).astype(np.float64)
    FNm = ((pred == 0) & (true == 1)).astype(np.float64)
    if prob is not None:
        k5, k8 = min(5, C), min(8, C)
        top = np.argsort(-prob, axis=1)[:, :k8]
        ttop = np.take_along_axis(true, top, axis=1)
        p5 = ttop[:, :k5].sum(1) / k5
        p8 = ttop[:, :k8].sum(1) / k8
    else:
        p5 = p8 = np.full(N, np.nan)

    gmask = {g: (garr == g) for g in groups}

    def agg_point():
        TP, FP, FN = tp.sum(), fp.sum(), fn.sum()
        f1, _, _ = micro_prf(TP, FP, FN)
        tpj, fpj, fnj = TPm.sum(0), FPm.sum(0), FNm.sum(0)
        dj = 2 * tpj + fpj + fnj
        macro = float(np.where(dj > 0, 2 * tpj / dj, 0.0).mean())
        return {"micro_f1": f1, "macro_f1": macro, "mean_auc": fast_auc(prob, true),
                "p_at_5": float(np.nanmean(p5)), "p_at_8": float(np.nanmean(p8))}

    def group_point(g):
        m = gmask[g]
        TP, FP, FN = tp[m].sum(), fp[m].sum(), fn[m].sum()
        f1, pr, rc = micro_prf(TP, FP, FN)
        nm = int(m.sum())
        ppr = float(pred[m].mean()) if nm else float("nan")
        prev = float(true[m].mean()) if nm else float("nan")
        auc = fast_auc(prob[m], true[m]) if prob is not None else float("nan")
        return {"n": nm, "n_pos_cells": int(true[m].sum()), "prevalence": prev,
                "micro_f1": f1, "precision": pr, "recall": rc, "ppr": ppr, "auc": auc}

    ap = agg_point()
    gp = {g: group_point(g) for g in groups}
    ref = max((g for g in groups if gp[g]["n"] > 0), key=lambda g: gp[g]["micro_f1"], default=groups[0])
    disp_point = (max(gp[g]["micro_f1"] for g in groups) - min(gp[g]["micro_f1"] for g in groups)) \
        if len(groups) > 1 else 0.0

    # ---- bootstrap ----
    rng = np.random.default_rng(args.seed)
    A = {k: [] for k in ap}
    G = {g: {k: [] for k in ("micro_f1", "precision", "recall", "ppr", "prevalence", "auc")} for g in groups}
    disp_samples, gap_samples = [], {g: [] for g in groups}
    for _ in range(args.n_bootstrap):
        idx = rng.integers(0, N, N)
        TP, FP, FN = tp[idx].sum(), fp[idx].sum(), fn[idx].sum()
        A["micro_f1"].append(micro_prf(TP, FP, FN)[0])
        tpj, fpj, fnj = TPm[idx].sum(0), FPm[idx].sum(0), FNm[idx].sum(0)
        dj = 2 * tpj + fpj + fnj
        A["macro_f1"].append(float(np.where(dj > 0, 2 * tpj / dj, 0.0).mean()))
        A["mean_auc"].append(fast_auc(prob[idx] if prob is not None else None, true[idx]))
        A["p_at_5"].append(float(np.nanmean(p5[idx])))
        A["p_at_8"].append(float(np.nanmean(p8[idx])))
        garr_b = garr[idx]
        f1_b = {}
        for g in groups:
            m = garr_b == g
            if not m.any():
                f1_b[g] = float("nan")
                for k in G[g]:
                    G[g][k].append(float("nan"))
                continue
            ii = idx[m]
            tpg, fpg, fng = tp[ii].sum(), fp[ii].sum(), fn[ii].sum()
            f1g, prg, rcg = micro_prf(tpg, fpg, fng)
            f1_b[g] = f1g
            G[g]["micro_f1"].append(f1g)
            G[g]["precision"].append(prg)
            G[g]["recall"].append(rcg)
            G[g]["ppr"].append(float(pred[ii].mean()))
            G[g]["prevalence"].append(float(true[ii].mean()))
            G[g]["auc"].append(fast_auc(prob[ii] if prob is not None else None, true[ii]))
        valid = [v for v in f1_b.values() if not math.isnan(v)]
        disp_samples.append(max(valid) - min(valid) if len(valid) > 1 else float("nan"))
        for g in groups:                                  # paired gap vs the reference group
            gap_samples[g].append((f1_b[ref] - f1_b[g]) if not math.isnan(f1_b[g]) and
                                  not math.isnan(f1_b[ref]) else float("nan"))

    out = {
        "attribute": attribute, "constraint": thr_meta.get("constraint"), "split": args.split,
        "n_admissions": N, "n_codes": C, "n_bootstrap": args.n_bootstrap, "seed": args.seed,
        "has_prob": has_prob, "thresholds_reapplied": has_prob,
        "groups": groups, "reference_group": ref, "min_pos_for_reliable": min_pos,
        "aggregate": {k: summ(ap[k], A[k]) for k in ap},
        "per_group": {g: {**{m: summ(gp[g][m], G[g][m]) for m in G[g]},
                          "n": gp[g]["n"], "n_pos_cells": gp[g]["n_pos_cells"],
                          "reliable": bool(gp[g]["n_pos_cells"] >= min_pos)} for g in groups},
        "disparity": {
            "max_min_micro_f1": summ(disp_point, disp_samples),
            "gap_vs_reference_micro_f1": {g: summ(gp[ref]["micro_f1"] - gp[g]["micro_f1"], gap_samples[g])
                                          for g in groups},
        },
        "note": ("test requires probe test probabilities (train_probes saves only val/train); "
                 "for val, probes/<tid>/predictions_val.parquet supplies 'prob'."),
    }
    out_path = Path(args.out) if args.out else pred_path.parent / f"metrics_fair_{attribute}_{args.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ev.clean_nan(out), indent=2))

    print("=" * 72)
    print(f"{attribute} / {thr_meta.get('constraint')} on {args.split}  (n={N}, ref group={ref})")
    a = out["aggregate"]
    print(f"  micro-F1 {ev.fmt(a['micro_f1']['point'])} [{ev.fmt(a['micro_f1']['ci_lo'])}, "
          f"{ev.fmt(a['micro_f1']['ci_hi'])}]   mean AUC {ev.fmt(a['mean_auc']['point'])}")
    d = out["disparity"]["max_min_micro_f1"]
    print(f"  micro-F1 disparity (max-min) {ev.fmt(d['point'])} [{ev.fmt(d['ci_lo'])}, {ev.fmt(d['ci_hi'])}]")
    for g in groups:
        pg = out["per_group"][g]
        flag = "" if pg["reliable"] else "  ⚠ low n_pos"
        print(f"    {g:10s} n={pg['n']:6d}  F1 {ev.fmt(pg['micro_f1']['point'])} "
              f"[{ev.fmt(pg['micro_f1']['ci_lo'])}, {ev.fmt(pg['micro_f1']['ci_hi'])}]{flag}")
    print(f"\nWrote {out_path}")
    return out


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fair-predictions", "--predictions", dest="fair_predictions", required=True,
                    help="long parquet with raw probe 'prob' (preferred) or binary 'pred' for the split")
    ap.add_argument("--thresholds", required=True, help="fair_probes thresholds_<attr>_<constraint>.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    ap.add_argument("--cohort", default=str(COHORT))
    ap.add_argument("--codes", default=str(CODES))
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())

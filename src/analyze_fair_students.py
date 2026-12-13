"""Comprehensive analysis of the fair-distilled ModernBERT students.

For each (attribute, constraint) fair student under
${SCRATCH_ROOT}/student_fair/<teacher-id>/<attr>_<constraint>/ we: ensure test predictions
exist, tune per-code F1 thresholds on val, apply them to
test, and report test metrics (micro/macro-F1, mean AUC, P@5, P@8) with document-level
bootstrap CIs. We then compute per-subgroup metrics on the constraint's target attribute and
compare the fair student's disparity to the plain baseline student's -- the key question being
whether the constraint LEVELS UP (lifts the worst-off group) or just LEVELS DOWN (cuts the gap
by dragging the best group / overall utility down).

Outputs:
  results/fair_students_summary.{md,json}                     (all 12 side-by-side + baseline)
  results/fair_students_<attr>_<constraint>.{md,json}         (per student)

Resumable/idempotent: existing predictions_test.parquet are reused (only generated if missing);
the analysis is deterministic (seed 42), so re-running reproduces identical outputs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_pipeline as ev
from paths import DATA_ROOT, SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent
ATTRS = ["race", "insurance_group", "age_bucket", "language"]
CONSTRAINTS = ["demographic_parity", "equal_opportunity", "recall_min"]
CONFIGS = [(a, c) for a in ATTRS for c in CONSTRAINTS]        # 12
GROUP_ORDER = {
    "race": ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"],
    "insurance_group": ["Medicare", "Medicaid", "Private", "Other"],
    "age_bucket": ["18-40", "40-60", "60-80", "80+"],
    "language": ["English", "Non-English"],
}
# (metric the constraint targets, mode) -- gap = max-min, min = floor
TARGET = {"demographic_parity": ("ppr", "gap"), "equal_opportunity": ("recall", "gap"),
          "recall_min": ("recall", "min")}
MK = [("micro_f1", "micro-F1"), ("macro_f1", "macro-F1"), ("mean_auc", "mean AUC"),
      ("p_at_5", "P@5"), ("p_at_8", "P@8")]
GRID = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 4)
EPS = 0.005


# ---- demographics ----

def age_bucket(a):
    return "18-40" if a < 40 else "40-60" if a < 60 else "60-80" if a < 80 else "80+"


def attr_values(cohort, attribute):
    if attribute == "age_bucket":
        return {int(h): age_bucket(a) for h, a in zip(cohort["hadm_id"], cohort["age_at_admission"])}
    col = {"race": "race_group", "insurance_group": "insurance_group", "language": "language_group"}[attribute]
    return {int(h): v for h, v in zip(cohort["hadm_id"].astype(int), cohort[col])}


# ---- metrics ----

def fast_auc(prob, true):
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


def overall_metrics(true, pred, prob, n_boot, seed):
    """Point (exact, via compute_block) + bootstrap 95% CI for the 5 headline metrics."""
    point = ev.compute_block(true, pred, prob)
    N, K = true.shape
    TPm = ((pred == 1) & (true == 1)).astype(np.float64)
    FPm = ((pred == 1) & (true == 0)).astype(np.float64)
    FNm = ((pred == 0) & (true == 1)).astype(np.float64)
    tp, fp, fn = TPm.sum(1), FPm.sum(1), FNm.sum(1)
    k5, k8 = min(5, K), min(8, K)
    top = np.argsort(-prob, axis=1)[:, :k8]
    ttop = np.take_along_axis(true, top, axis=1)
    p5, p8 = ttop[:, :k5].sum(1) / k5, ttop[:, :k8].sum(1) / k8

    def one(idx):
        TP, FP, FN = tp[idx].sum(), fp[idx].sum(), fn[idx].sum()
        den = 2 * TP + FP + FN
        tpj, fpj, fnj = TPm[idx].sum(0), FPm[idx].sum(0), FNm[idx].sum(0)
        dj = 2 * tpj + fpj + fnj
        return {"micro_f1": 2 * TP / den if den > 0 else 0.0,
                "macro_f1": float(np.where(dj > 0, 2 * tpj / dj, 0.0).mean()),
                "mean_auc": fast_auc(prob[idx], true[idx]),
                "p_at_5": float(p5[idx].mean()), "p_at_8": float(p8[idx].mean())}

    rng = np.random.default_rng(seed)
    samp = {k: [] for k, _ in MK}
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        for k, v in one(idx).items():
            samp[k].append(v)
    out = {}
    for k, _ in MK:
        a = np.array(samp[k], dtype=np.float64)
        a = a[~np.isnan(a)]
        out[k] = {"point": float(point[k]),
                  "ci_lo": float(np.percentile(a, 2.5)) if len(a) else None,
                  "ci_hi": float(np.percentile(a, 97.5)) if len(a) else None}
    return out


def per_group(true, pred, garr, order):
    groups = [g for g in order if (garr == g).any()]
    groups += [g for g in pd.unique(garr) if g not in groups]
    out = {}
    for g in groups:
        m = garr == g
        if not m.any():
            continue
        tp = int(((pred[m] == 1) & (true[m] == 1)).sum())
        fp = int(((pred[m] == 1) & (true[m] == 0)).sum())
        fn = int(((pred[m] == 0) & (true[m] == 1)).sum())
        den = 2 * tp + fp + fn
        out[g] = {"n": int(m.sum()), "n_pos": int(true[m].sum()),
                  "micro_f1": float(2 * tp / den) if den > 0 else 0.0,
                  "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan"),
                  "ppr": float(pred[m].mean())}
    return out


def micro_f1_gap(pg):
    vals = [b["micro_f1"] for b in pg.values() if b["n"] > 0]
    return (max(vals) - min(vals)) if len(vals) > 1 else 0.0


def target_disparity(pg, constraint):
    metric, mode = TARGET[constraint]
    if metric == "ppr":
        vals = [b["ppr"] for b in pg.values() if b["n"] > 0]
    else:
        vals = [b["recall"] for b in pg.values() if b["n_pos"] > 0 and not math.isnan(b["recall"])]
    if not vals:
        return float("nan")
    if mode == "min":
        return float(min(vals))
    return (max(vals) - min(vals)) if len(vals) > 1 else 0.0


def verdict(fair_pg, base_pg, fair_micro, base_micro):
    fg = {g: b["micro_f1"] for g, b in fair_pg.items() if b["n"] > 0}
    bg = {g: b["micro_f1"] for g, b in base_pg.items() if b["n"] > 0}
    gap_f, gap_b = micro_f1_gap(fair_pg), micro_f1_gap(base_pg)
    worst = min(bg, key=bg.get) if bg else None
    best = max(bg, key=bg.get) if bg else None
    d_worst = (fg.get(worst, float("nan")) - bg[worst]) if worst is not None else float("nan")
    d_best = (fg.get(best, float("nan")) - bg[best]) if best is not None else float("nan")
    d_util = fair_micro - base_micro
    if gap_f < gap_b - EPS:
        if d_worst > EPS:
            v = "LEVELED UP — worst-off group improved"
        elif d_best < -EPS:
            v = "LEVELED DOWN — gap cut by lowering the best group"
        else:
            v = "disparity reduced — mixed/small group changes"
    elif gap_f > gap_b + EPS:
        v = "disparity INCREASED"
    else:
        v = "disparity ~unchanged"
    leveling_down = bool(gap_f < gap_b - EPS and d_worst <= EPS and d_util < -EPS)
    return {"verdict": v, "leveling_down": leveling_down,
            "micro_f1_gap_baseline": gap_b, "micro_f1_gap_fair": gap_f,
            "worst_group": worst, "best_group": best,
            "delta_worst_group_micro_f1": None if math.isnan(d_worst) else d_worst,
            "delta_best_group_micro_f1": None if math.isnan(d_best) else d_best,
            "delta_overall_micro_f1": d_util}


# ---- IO + prediction handling ----

def tune_thresholds(prob, true):
    from sklearn.metrics import f1_score
    thr = np.full(prob.shape[1], 0.5)
    for j in range(prob.shape[1]):
        if true[:, j].sum() == 0:
            continue
        best = -1.0
        for t in GRID:
            f = f1_score(true[:, j], (prob[:, j] >= t).astype(int), zero_division=0)
            if f > best:
                best, thr[j] = f, float(t)
    return thr


def load_pred(path, codes):
    df = pd.read_parquet(path)
    piv = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=codes)
    hadm = np.array([int(h) for h in piv.index])
    prob = np.nan_to_num(piv.to_numpy(np.float64), nan=0.0)
    return hadm, prob


def labels_for(label_of, hadm):
    miss = [int(h) for h in hadm if int(h) not in label_of]
    if miss:
        sys.exit(f"ERROR: {len(miss)} hadm_ids missing from cohort labels (e.g. {miss[:3]})")
    return np.array([label_of[int(h)] for h in hadm], dtype=np.int8)


def ensure_predictions(student_dir, code_list, cohort, args):
    """Generate predictions_{val,test}.parquet from the checkpoint if missing (else no-op)."""
    need = [f for f in ("predictions_val.parquet", "predictions_test.parquet")
            if not (student_dir / f).exists()]
    if not need:
        return
    ckpt = student_dir / "modernbert_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"missing {need} and no checkpoint {ckpt} to generate from")

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import distill_to_modernbert as dm

    d = torch.load(ckpt, map_location="cpu")
    student_id = d.get("student_id", "answerdotai/ModernBERT-base")
    max_len = d.get("config", {}).get("max_length", dm.MAX_NOTE_TOKENS)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(student_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        student_id, num_labels=len(code_list), problem_type="multi_label_classification")
    model.load_state_dict(d["state_dict"])
    model.to(device)

    splits = [f.split("_")[1].split(".")[0] for f in need]   # val / test
    ids = set()
    for sp in splits:
        ids.update(int(h) for h in cohort[cohort["split"] == sp]["hadm_id"])
    note_text = dm.load_notes(args.notes_path, ids)
    collate = dm.make_collate(tokenizer)

    def amp_ctx():
        from contextlib import nullcontext
        return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

    for sp in splits:
        hadm, data, Y = dm.build_split(sp, cohort, note_text, code_list, tokenizer, max_len, 0)
        loader = DataLoader(data, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)
        probs = dm.predict_probs(model, loader, device, amp_ctx)
        dm.long_preds(hadm, probs, Y, code_list).to_parquet(
            student_dir / f"predictions_{sp}.parquet", index=False)
        print(f"  generated predictions_{sp}.parquet for {student_dir.name} ({len(hadm)} adm)",
              file=sys.stderr)


def tuned_test(student_dir, code_list, label_of, cohort, args):
    """Ensure preds, tune per-code thresholds on val, return (test_hadm, prob, pred, true)."""
    ensure_predictions(student_dir, code_list, cohort, args)
    val_hadm, val_prob = load_pred(student_dir / "predictions_val.parquet", code_list)
    test_hadm, test_prob = load_pred(student_dir / "predictions_test.parquet", code_list)
    true_val = labels_for(label_of, val_hadm)
    true_test = labels_for(label_of, test_hadm)
    thr = tune_thresholds(val_prob, true_val)
    pred_test = (test_prob >= thr).astype(int)
    return test_hadm, test_prob, pred_test, true_test


# ---- per-student analysis ----

def analyze_student(attr, constraint, student_dir, code_list, label_of, cohort, base, args):
    test_hadm, prob, pred, true = tuned_test(student_dir, code_list, label_of, cohort, args)
    overall = overall_metrics(true, pred, prob, args.n_bootstrap, args.seed)

    g_of = attr_values(cohort, attr)
    garr = np.array([g_of[int(h)] for h in test_hadm])
    fair_pg = per_group(true, pred, garr, GROUP_ORDER[attr])
    base_pg = base["per_group"][attr]

    v = verdict(fair_pg, base_pg, overall["micro_f1"]["point"], base["overall"]["micro_f1"]["point"])
    disp_fair = target_disparity(fair_pg, constraint)
    disp_base = target_disparity(base_pg, constraint)
    return {
        "attribute": attr, "constraint": constraint, "dir": str(student_dir),
        "n_test": int(len(test_hadm)), "available": True,
        "overall": overall,
        "per_group": fair_pg,
        "baseline_per_group": base_pg,
        "target_metric": TARGET[constraint][0], "target_mode": TARGET[constraint][1],
        "target_disparity_fair": disp_fair, "target_disparity_baseline": disp_base,
        "target_disparity_delta": (disp_fair - disp_base) if not (math.isnan(disp_fair) or math.isnan(disp_base)) else None,
        **v,
    }


def compute_baseline(baseline_dir, code_list, label_of, cohort, args):
    test_hadm, prob, pred, true = tuned_test(baseline_dir, code_list, label_of, cohort, args)
    overall = overall_metrics(true, pred, prob, args.n_bootstrap, args.seed)
    pg = {}
    for attr in ATTRS:
        g_of = attr_values(cohort, attr)
        garr = np.array([g_of[int(h)] for h in test_hadm])
        pg[attr] = per_group(true, pred, garr, GROUP_ORDER[attr])
    return {"overall": overall, "per_group": pg, "n_test": int(len(test_hadm))}


# ---- run ----

def run(args):
    code_list = [c["icd_code"] for c in json.load(open(args.codes))]
    cohort = pd.read_parquet(args.cohort)
    label_of = {int(h): np.asarray(v, dtype=np.int8)
                for h, v in zip(cohort["hadm_id"], cohort["label_vector"])}

    baseline_dir = Path(args.baseline_dir) / args.teacher_id
    if not (baseline_dir / "predictions_test.parquet").exists() and not (baseline_dir / "modernbert_best.pt").exists():
        sys.exit(f"ERROR: baseline student not found at {baseline_dir} (need predictions_test.parquet "
                 f"or modernbert_best.pt to generate it).")
    print(f"Baseline student: {baseline_dir}", file=sys.stderr)
    base = compute_baseline(baseline_dir, code_list, label_of, cohort, args)

    fair_root = Path(args.fair_dir) / args.teacher_id
    results, missing = [], []
    for attr, constraint in CONFIGS:
        sd = fair_root / f"{attr}_{constraint}"
        if not sd.exists():
            missing.append(f"{attr}_{constraint}")
            results.append({"attribute": attr, "constraint": constraint, "dir": str(sd),
                            "available": False, "reason": "directory not found"})
            continue
        try:
            r = analyze_student(attr, constraint, sd, code_list, label_of, cohort, base, args)
        except (FileNotFoundError, KeyError, ValueError) as e:
            missing.append(f"{attr}_{constraint}")
            r = {"attribute": attr, "constraint": constraint, "dir": str(sd),
                 "available": False, "reason": f"{type(e).__name__}: {e}"}
        results.append(r)
        write_student_files(r, base, args)
        st = "unavailable" if not r.get("available") else \
            f"micro={ev.fmt(r['overall']['micro_f1']['point'])} verdict={r['verdict']}"
        print(f"  [{attr}_{constraint}] {st}", file=sys.stderr)

    payload = {"teacher_id": args.teacher_id, "n_bootstrap": args.n_bootstrap, "seed": args.seed,
               "baseline": base, "students": results, "missing": missing}
    RES = REPO / "results"
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "fair_students_summary.json").write_text(json.dumps(ev.clean_nan(payload), indent=2))
    (RES / "fair_students_summary.md").write_text(build_summary_md(payload))

    n_ok = sum(1 for r in results if r.get("available"))
    n_ld = sum(1 for r in results if r.get("leveling_down"))
    print("=" * 64)
    print(f"Fair students analysed: {n_ok}/{len(CONFIGS)} available, {n_ld} flagged leveling-down")
    if missing:
        print(f"  missing/unavailable: {', '.join(missing)}")
    print(f"Wrote {RES / 'fair_students_summary.json'}\n      {RES / 'fair_students_summary.md'}")
    return payload


# ---- markdown ----

def cell(m):
    if m is None or m.get("point") is None or (isinstance(m["point"], float) and math.isnan(m["point"])):
        return "n/a"
    if m.get("ci_lo") is None:
        return f"{m['point']:.4f}"
    return f"{m['point']:.4f} [{m['ci_lo']:.4f}, {m['ci_hi']:.4f}]"


def fnum(v, nd=4):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def build_summary_md(p):
    base, results = p["baseline"], p["students"]
    L = [f"# Fair-distilled students — {p['teacher_id']}\n",
         f"All {len(CONFIGS)} (attribute × constraint) fair students vs the plain baseline student, "
         f"on test. Per-code F1 thresholds tuned on val, applied to test. Metrics are point "
         f"[95% CI] from {p['n_bootstrap']:,} document-level bootstrap resamples (seed {p['seed']}). "
         "**Leveling-down** = the constraint cut the subgroup micro-F1 gap without lifting the "
         "worst-off group and while dropping overall utility.\n"]
    if p["missing"]:
        L.append(f"> ⚠️ Unavailable: {', '.join(p['missing'])}.\n")

    L.append("## Overall metrics (test)\n")
    L.append("| Config | " + " | ".join(h for _, h in MK) + " | Δmicro vs base | verdict |")
    L.append("|---|" + "---|" * len(MK) + "---:|---|")
    bo = base["overall"]
    L.append(f"| **baseline** | " + " | ".join(cell(bo[k]) for k, _ in MK) + " | — | — |")
    for r in results:
        if not r.get("available"):
            L.append(f"| {r['attribute']}_{r['constraint']} | " + " | ".join(["n/a"] * len(MK))
                     + " | — | _unavailable_ |")
            continue
        o = r["overall"]
        dmi = r["delta_overall_micro_f1"]
        flag = " ⚠️LD" if r.get("leveling_down") else ""
        L.append(f"| {r['attribute']}_{r['constraint']} | " + " | ".join(cell(o[k]) for k, _ in MK)
                 + f" | {dmi:+.4f} | {r['verdict']}{flag} |")
    L.append("")

    # Per-attribute disparity tables
    L.append("## Per-attribute subgroup micro-F1 + disparity (test)\n")
    for attr in ATTRS:
        rs = [r for r in results if r["attribute"] == attr and r.get("available")]
        L.append(f"### {attr}\n")
        groups = [g for g in GROUP_ORDER[attr] if g in base["per_group"][attr]]
        L.append("| Variant | " + " | ".join(groups) + " | micro-F1 gap | target disparity |")
        L.append("|---|" + "---:|" * len(groups) + "---:|---:|")
        bpg = base["per_group"][attr]
        L.append("| baseline | " + " | ".join(fnum(bpg[g]["micro_f1"]) for g in groups)
                 + f" | {fnum(micro_f1_gap(bpg))} | — |")
        for r in rs:
            fpg = r["per_group"]
            cells = " | ".join(fnum(fpg.get(g, {}).get("micro_f1")) for g in groups)
            tgt = f"{fnum(r['target_disparity_baseline'])}→{fnum(r['target_disparity_fair'])}"
            L.append(f"| {r['constraint']} | {cells} | {fnum(r['micro_f1_gap_fair'])} | {tgt} |")
        L.append("")

    # Significance-free leveling verdict summary
    L.append("## Leveling verdict summary\n")
    L.append("| Config | micro-F1 gap (base→fair) | Δworst grp | Δbest grp | Δoverall micro | verdict |")
    L.append("|---|---:|---:|---:|---:|---|")
    for r in results:
        if not r.get("available"):
            continue
        L.append(f"| {r['attribute']}_{r['constraint']} | "
                 f"{fnum(r['micro_f1_gap_baseline'])}→{fnum(r['micro_f1_gap_fair'])} | "
                 f"{fnum(r['delta_worst_group_micro_f1'])} | {fnum(r['delta_best_group_micro_f1'])} | "
                 f"{r['delta_overall_micro_f1']:+.4f} | {r['verdict']}"
                 + (" ⚠️" if r.get("leveling_down") else "") + " |")
    L.append("")
    return "\n".join(L) + "\n"


def write_student_files(r, base, args):
    RES = REPO / "results"
    RES.mkdir(parents=True, exist_ok=True)
    tag = f"{r['attribute']}_{r['constraint']}"
    (RES / f"fair_students_{tag}.json").write_text(
        json.dumps(ev.clean_nan({"baseline_overall": base["overall"], **r}), indent=2))

    attr = r["attribute"]
    groups = [g for g in GROUP_ORDER[attr] if g in r["per_group"] or g in r["baseline_per_group"]]
    L = [f"# Fair student — {tag}\n",
         f"n_test = {r['n_test']:,}. Constraint targets **{r['target_metric']}** "
         f"({r['target_mode']}) on **{attr}**.\n",
         f"**Verdict: {r['verdict']}**" + (" ⚠️ leveling-down" if r.get("leveling_down") else "") + "\n"]
    L.append("## Overall (test)\n| Metric | Fair | Baseline |\n|---|---|---|")
    for k, lbl in MK:
        L.append(f"| {lbl} | {cell(r['overall'][k])} | {cell(base['overall'][k])} |")
    L.append("")
    L.append("## Per subgroup (micro-F1 / recall / PPR)\n")
    L.append("| Group | n | n_pos | fair micro-F1 | base micro-F1 | fair recall | fair PPR |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for g in groups:
        f = r["per_group"].get(g, {})
        b = r["baseline_per_group"].get(g, {})
        L.append(f"| {g} | {f.get('n', b.get('n', 0)):,} | {f.get('n_pos', b.get('n_pos', 0)):,} | "
                 f"{fnum(f.get('micro_f1'))} | {fnum(b.get('micro_f1'))} | "
                 f"{fnum(f.get('recall'))} | {fnum(f.get('ppr'))} |")
    L.append(f"\nmicro-F1 gap: baseline {fnum(r['micro_f1_gap_baseline'])} → fair "
             f"{fnum(r['micro_f1_gap_fair'])}. Target disparity ({r['target_metric']}): "
             f"{fnum(r['target_disparity_baseline'])} → {fnum(r['target_disparity_fair'])}.\n")
    (RES / f"fair_students_{tag}.md").write_text("\n".join(L) + "\n")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--fair-dir", default=SCRATCH_ROOT + "/student_fair")
    ap.add_argument("--baseline-dir", default=SCRATCH_ROOT + "/student")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--notes-path", default=DATA_ROOT + "/mimic_notes/discharge.csv.gz",
                    help="only needed if test predictions must be generated")
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--device", default="", help="cuda/cpu for prediction generation (default auto)")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

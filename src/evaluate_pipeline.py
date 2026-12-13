"""Master evaluation: unified + subgroup metrics across every pipeline stage.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from paths import DATA_ROOT, SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

RACE_ORDER = ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"]
INS_ORDER = ["Medicare", "Medicaid", "Private", "Other"]
AGE_ORDER = ["18-40", "40-60", "60-80", "80+"]


def age_bucket(a):
    if a < 40:
        return "18-40"
    if a < 60:
        return "40-60"
    if a < 80:
        return "60-80"
    return "80+"


# ---- loaders (each returns hadm_ids[int], prob[N,K], pred[N,K], all in codes order) ----

def load_long(path, code_list, threshold):
    df = pd.read_parquet(path)
    prob = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=code_list)
    hadm_ids = [int(h) for h in prob.index]
    prob_mat = np.nan_to_num(prob.to_numpy(dtype=np.float32), nan=0.0)
    # Prefer an explicit pred column if the file has one (e.g. PLM-ICD); else threshold
    if "pred" in df.columns:
        pred = df.pivot_table(index="hadm_id", columns="code", values="pred").reindex(columns=code_list)
        pred_mat = np.nan_to_num(pred.to_numpy(dtype=np.float32), nan=0.0).astype(int)
    else:
        pred_mat = (prob_mat >= threshold).astype(int)
    return hadm_ids, prob_mat, pred_mat


def load_wide_teacher(path, code_list, threshold):
    df = pd.read_parquet(path)
    hadm_ids = [int(h) for h in df["hadm_id"]]
    pred = np.array([list(row) for row in df["pred_vector"]], dtype=np.int8)
    if "yes_scores" in df.columns:
        # yes_scores carries None where the model's <answer> tag was missing -> score 0 for ranking
        prob = np.array([[0.0 if v is None else float(v) for v in row] for row in df["yes_scores"]],
                        dtype=np.float32)
        prob = np.nan_to_num(prob, nan=0.0)
    else:
        # Older pilots have no soft scores; rank P@k by the binary YES/NO decision
        prob = pred.astype(np.float32)
    return hadm_ids, prob, pred


# ---- metrics --------------------------------------------------------------

def precision_at_k(prob, true, k):
    vals = []
    for i in range(len(true)):
        topk = np.argsort(-prob[i])[:k]
        vals.append(true[i, topk].sum() / k)
    return float(np.mean(vals)) if vals else float("nan")


def compute_block(true, pred, prob):
    from sklearn.metrics import f1_score, roc_auc_score

    n = len(true)
    if n == 0:
        return {"n_admissions": 0, "micro_f1": float("nan"), "macro_f1": float("nan"),
                "mean_auc": float("nan"), "p_at_5": float("nan"), "p_at_8": float("nan")}
    aucs = []
    for j in range(true.shape[1]):
        yj = true[:, j]
        if yj.min() != yj.max():  # both classes present in this subgroup
            aucs.append(roc_auc_score(yj, prob[:, j]))
    return {
        "n_admissions": int(n),
        "micro_f1": float(f1_score(true, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        "mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "p_at_5": precision_at_k(prob, true, 5),
        "p_at_8": precision_at_k(prob, true, 8),
    }


def subgroup_blocks(true, pred, prob, group_arr, order):
    out = {}
    seen = [g for g in order if (group_arr == g).any()]
    extra = [g for g in pd.unique(group_arr) if g not in order]
    for g in seen + list(extra):
        idx = np.where(group_arr == g)[0]
        if len(idx):
            out[str(g)] = compute_block(true[idx], pred[idx], prob[idx])
    return out


def evaluate_stage(hadm_ids, prob, pred, label_of, demo):
    # Drop anything not in the cohort (shouldn't happen) so labels/demographics always align
    keep = [i for i, h in enumerate(hadm_ids) if h in label_of]
    if len(keep) < len(hadm_ids):
        print(f"  WARNING: {len(hadm_ids)-len(keep)} predicted hadm_ids missing from cohort, dropping",
              file=sys.stderr)
    keep = np.array(keep, dtype=int)
    hadm = [hadm_ids[i] for i in keep]
    prob, pred = prob[keep], pred[keep]
    true = np.array([label_of[h] for h in hadm], dtype=np.int8)

    race = np.array([demo["race"][h] for h in hadm])
    ins = np.array([demo["insurance"][h] for h in hadm])
    age = np.array([demo["age"][h] for h in hadm])
    return {
        "overall": compute_block(true, pred, prob),
        "by_race": subgroup_blocks(true, pred, prob, race, RACE_ORDER),
        "by_insurance": subgroup_blocks(true, pred, prob, ins, INS_ORDER),
        "by_age": subgroup_blocks(true, pred, prob, age, AGE_ORDER),
    }


# ---- reporting ------------------------------------------------------------

def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.4f}"


METRIC_COLS = [("micro_f1", "micro-F1"), ("macro_f1", "macro-F1"),
               ("mean_auc", "mean AUC"), ("p_at_5", "P@5"), ("p_at_8", "P@8")]


def overall_md(results, teacher_id):
    lines = [f"# Pipeline evaluation — {teacher_id}", "",
             "Headline metrics on the validation split, per pipeline stage.", "",
             "> **Coverage caveat:** stages cover different admission sets (see `n`). The "
             "prompted teacher is currently ~100 val admissions; probes/student cover all "
             "val. Do not compare micro-F1 across stages without checking `n`.", "",
             "| Stage | n | " + " | ".join(h for _, h in METRIC_COLS) + " |",
             "|---|---|" + "---|" * len(METRIC_COLS)]
    for stage, res in results.items():
        o = res["overall"]
        row = [stage, str(o["n_admissions"])] + [fmt(o[k]) for k, _ in METRIC_COLS]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def subgroup_table(title, blocks):
    lines = [f"### {title}", "",
             "| Group | n | " + " | ".join(h for _, h in METRIC_COLS) + " |",
             "|---|---|" + "---|" * len(METRIC_COLS)]
    micros = []
    for g, b in blocks.items():
        micros.append(b["micro_f1"])
        row = [g, str(b["n_admissions"])] + [fmt(b[k]) for k, _ in METRIC_COLS]
        lines.append("| " + " | ".join(row) + " |")
    # Disparity = worst-to-best micro-F1 gap across groups (the fairness number)
    valid = [m for m in micros if not (m is None or math.isnan(m))]
    if len(valid) > 1:
        gap = max(valid) - min(valid)
        lines += ["", f"_micro-F1 disparity (max − min) = **{gap:.4f}**_"]
    return "\n".join(lines) + "\n"


def fairness_md(results, teacher_id):
    lines = [f"# Fairness / subgroup analysis — {teacher_id}", "",
             "Metrics stratified by race, insurance, and age bucket, per stage. "
             "Disparity = the micro-F1 gap between the best- and worst-served subgroup.", ""]
    for stage, res in results.items():
        lines.append(f"## {stage}\n")
        lines.append(subgroup_table("By race", res["by_race"]))
        lines.append(subgroup_table("By insurance", res["by_insurance"]))
        lines.append(subgroup_table("By age", res["by_age"]))
    return "\n".join(lines)


def clean_nan(obj):
    if isinstance(obj, dict):
        return {k: clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def run(args):
    codes = json.load(open(args.codes))
    code_list = [c["icd_code"] for c in codes]

    cohort = pd.read_parquet(args.cohort)
    label_of = {int(h): np.array(v, dtype=np.int8) for h, v in zip(cohort["hadm_id"], cohort["label_vector"])}
    demo = {
        "race": dict(zip(cohort["hadm_id"].astype(int), cohort["race_group"])),
        "insurance": dict(zip(cohort["hadm_id"].astype(int), cohort["insurance_group"])),
        "age": {int(h): age_bucket(a) for h, a in zip(cohort["hadm_id"], cohort["age_at_admission"])},
    }

    tid = args.teacher_id
    stage_specs = [
        ("teacher_prompted", Path(args.teacher_preds), load_wide_teacher),
        ("probes", Path(args.probes_dir) / tid / "predictions_val.parquet", load_long),
        ("student", Path(args.student_dir) / tid / "predictions_val.parquet", load_long),
    ]
    if args.plm_preds:
        stage_specs.append(("plm_icd", Path(args.plm_preds), load_long))

    results = {}
    for name, path, loader in stage_specs:
        if not path.exists():
            print(f"[skip] {name}: no file at {path}", file=sys.stderr)
            continue
        print(f"[eval] {name}: {path}", file=sys.stderr)
        hadm_ids, prob, pred = loader(path, code_list, args.threshold)
        results[name] = evaluate_stage(hadm_ids, prob, pred, label_of, demo)

    if not results:
        sys.exit("ERROR: no prediction files found for any stage — nothing to evaluate")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"evaluation_{tid}.json"
    eval_md_path = out_dir / f"evaluation_{tid}.md"
    fair_md_path = out_dir / f"fairness_{tid}.md"

    payload = {"teacher_id": tid, "n_codes": len(code_list), "threshold": args.threshold,
               "stages": list(results.keys()), "results": results}
    json_path.write_text(json.dumps(clean_nan(payload), indent=2))
    eval_md_path.write_text(overall_md(results, tid))
    fair_md_path.write_text(fairness_md(results, tid))

    print("=" * 64)
    print(f"Evaluated stages: {', '.join(results.keys())}")
    for stage, res in results.items():
        o = res["overall"]
        print(f"  {stage:18s} n={o['n_admissions']:6d}  micro_f1={fmt(o['micro_f1'])}  "
              f"macro_f1={fmt(o['macro_f1'])}  mean_auc={fmt(o['mean_auc'])}")
    print(f"\nWrote {json_path}\n      {eval_md_path}\n      {fair_md_path}")
    return results, [json_path, eval_md_path, fair_md_path]


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--teacher-preds",
                    default=DATA_ROOT + "/icd-fairness-distillation/results/open_weights_pilot_n100.parquet")
    ap.add_argument("--probes-dir", default=SCRATCH_ROOT + "/probes")
    ap.add_argument("--student-dir", default=SCRATCH_ROOT + "/student")
    ap.add_argument("--plm-preds", default="", help="optional PLM-ICD baseline predictions (long format)")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--out-dir", default=str(REPO / "results"))
    ap.add_argument("--threshold", type=float, default=0.5)
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

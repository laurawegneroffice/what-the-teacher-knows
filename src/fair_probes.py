"""Enforce fairness directly on the trained probes with OxonFair.

The probes are 50 independent binary classifiers, and OxonFair's post-processing operates
per binary classifier, so group fairness can be imposed on the probe layer itself, before
distillation. For each probe and each protected attribute (race / insurance / age / language) we
refit per-group decision thresholds under a fairness constraint, then re-emit thresholded
train + val predictions (the train ones feed a later fair-distillation run).

OxonFair: github.com/oxfordinternetinstitute/oxonfair, arxiv.org/abs/2407.13710.

------------------------------------------------------------------------------------------
VERIFIED OxonFair pattern (read off oxonfair @ master, src/oxonfair/learners/fair.py):

    from oxonfair import DeepFairPredictor, DeepDataDict
    from oxonfair import group_metrics as gm

    # `score` must be 2-D; capped_identity inside OxonFair reads column 0 AS A LOGIT and
    # maps z -> [-z/2, z/2], so we pass the probe's positive-class logit in column 0.
    score = logit(prob).reshape(-1, 1)                      # (N, 1)

    # use_actual_groups=True -> use the explicit race/insurance/age groups (NOT a group
    # head) and learn a per-group threshold on the score.
    fp = DeepFairPredictor(y_val, score, groups_val, use_actual_groups=True)

    fp.fit(gm.f1, gm.demographic_parity, 0.02)              # fit(objective, constraint, value)
    #   equal opportunity  -> gm.recall.diff   (value = max allowed gap, e.g. 0.02)
    #   leveling-up        -> gm.recall.min    (value = a recall FLOOR, e.g. 0.50)

    preds = fp.predict(DeepDataDict(y, score, groups))      # binary; applies per-group thresholds

Per-group thresholds: with use_actual_groups the decision rule reduces to
"predict positive iff logit > c_g" (capped_identity + a per-group offset is monotonic in
score), so each c_g is recovered exactly as the boundary between the min positive-scored
and max negative-scored logit within group g. We report it back in probability space.
------------------------------------------------------------------------------------------

PHI: reads only probe predictions + demographic columns; never note text. Outputs are
thresholds, aggregate metrics, and binary predictions.
"""

import argparse
import io
import json
import math
import sys
import time
import warnings
from collections import Counter
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
import pandas as pd
from paths import SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

DEFAULT_PROBES_DIR = SCRATCH_ROOT + "/probes"
DEFAULT_OUT = SCRATCH_ROOT + "/fair_probes"

# (canonical attribute name, cohort column or special) -- canonical name is used in filenames
ATTRIBUTES = {
    "race": "race_group",
    "insurance_group": "insurance_group",
    "age_bucket": "__age__",
    "language": "language_group",
    # aliases
    "insurance": "insurance_group",
    "age": "__age__",
    "race_group": "race_group",
    "language_group": "language_group",
}
CANON = {"race": "race", "race_group": "race", "insurance": "insurance_group",
         "insurance_group": "insurance_group", "age": "age_bucket", "age_bucket": "age_bucket",
         "language": "language", "language_group": "language"}

ALL_ATTRIBUTES = ["race", "insurance_group", "age_bucket", "language"]
ALL_CONSTRAINTS = ["demographic_parity", "equal_opportunity", "recall_min", "f1_diff"]
CONSTRAINT_DEFAULT = {"demographic_parity": 0.02, "equal_opportunity": 0.02, "recall_min": 0.5, "f1_diff": 0.02}


def age_bucket(a):
    if a < 40:
        return "18-40"
    if a < 60:
        return "40-60"
    if a < 80:
        return "60-80"
    return "80+"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    if z == float("inf"):
        return 1.0
    if z == float("-inf"):
        return 0.0
    if math.isnan(z):
        return float("nan")
    return 1.0 / (1.0 + math.exp(-z))


def attr_values(cohort, attribute):
    spec = ATTRIBUTES[attribute]
    if spec == "__age__":
        return {int(h): age_bucket(a) for h, a in zip(cohort["hadm_id"], cohort["age_at_admission"])}
    return {int(h): v for h, v in zip(cohort["hadm_id"].astype(int), cohort[spec])}


def resolve_constraint(name, gm):
    if name == "f1_diff":
        return gm.f1.diff
    if name == "demographic_parity":
        return gm.demographic_parity
    if name == "equal_opportunity":
        # measures.md: equal opportunity AKA recall.diff; prefer a named alias if present
        return getattr(gm, "equal_opportunity", gm.recall.diff)
    if name == "recall_min":
        return gm.recall.min
    raise ValueError(f"unknown constraint {name}")


# ---- metric helpers (operate on one code's binary vectors over a row subset) ----

def _f1_pr_re(y, pred):
    from sklearn.metrics import f1_score, precision_score, recall_score
    return (float(f1_score(y, pred, zero_division=0)),
            float(precision_score(y, pred, zero_division=0)),
            float(recall_score(y, pred, zero_division=0)))


def overall_block(y, pred):
    f1, pr, re = _f1_pr_re(y, pred)
    return {"f1": f1, "precision": pr, "recall": re, "ppr": float(pred.mean()),
            "n": int(len(y)), "n_pos": int(y.sum())}


def per_group_block(y, pred, gcode, names, min_pos):
    out = {}
    for cid, name in names.items():
        m = gcode == cid
        if not m.any():
            continue
        f1, pr, re = _f1_pr_re(y[m], pred[m])
        npos = int(y[m].sum())
        out[name] = {"n": int(m.sum()), "n_pos": npos, "ppr": float(pred[m].mean()),
                     "f1": f1, "precision": pr, "recall": re,
                     "reliable": bool(npos >= min_pos)}
    return out


def disparity(per_group, constraint):
    # The fairness number this constraint targets, computed from predictions for transparency
    if constraint == "demographic_parity":
        pprs = [b["ppr"] for b in per_group.values()]
        return max(pprs) - min(pprs) if len(pprs) > 1 else 0.0
    # f1_diff targets the per-group F1 gap. Before this branch existed the function fell
    # through to min(recall) for f1_diff, so an f1_diff run recorded a recall floor as its
    # "disparity" and its constraint_satisfied flag asked whether that floor was <= 0.02.
    #
    # RERUN NOTE: this only changes what gets RECORDED. Every disparity() call sits after the
    # OxonFair fit and after fair_val/fair_train are computed, and nothing downstream reads
    # the recorded value back, so re-running fair_probes.py from scratch reproduces
    # byte-identical predictions_{val,train}_<attr>_<constraint>.parquet files. What changes,
    # for f1_diff configurations only, is per_code[*]["*"]["disparity"],
    # per_code[*]["constraint_satisfied"], and the aggregate mean_disparity_* /
    # n_codes_constraint_satisfied fields in thresholds_<attr>_f1_diff.json -- which become
    # correct. Existing JSONs produced before this fix carry the old, wrong values for
    # f1_diff; the reported analysis does not rely on them (see analyze_fairness_results.py,
    # which recomputes the f1_diff achievement rate from predictions).
    #
    # No positives filter here, matching demographic_parity: a group with no positives has a
    # defined F1 of 0, and fairness_eval_common.constraint_metric() treats it the same way, so
    # the patched value agrees with the reconstruction scripts.
    if constraint == "f1_diff":
        f1s = [b["f1"] for b in per_group.values()]
        return max(f1s) - min(f1s) if len(f1s) > 1 else 0.0
    # EO / recall_min look at recall, but only over groups that actually have positives
    recalls = [b["recall"] for b in per_group.values() if b["n_pos"] > 0]
    if not recalls:
        return float("nan")
    if constraint == "equal_opportunity":
        return max(recalls) - min(recalls)
    return min(recalls)  # recall_min: the floor we're lifting


def recover_thresholds(z, pred, gcode, names, y, min_pos):
    out = {}
    for cid, name in names.items():
        m = gcode == cid
        if not m.any():
            continue
        zz, pp = z[m], pred[m]
        pos, neg = zz[pp == 1], zz[pp == 0]
        if len(pos) and len(neg):
            thr_logit = float((pos.min() + neg.max()) / 2)
        elif len(pos):          # everyone in this group predicted positive
            thr_logit = float("-inf")
        elif len(neg):
            thr_logit = float("inf")
        else:
            thr_logit = float("nan")
        npos = int(y[m].sum())
        out[name] = {"threshold_prob": sigmoid(thr_logit), "threshold_logit": thr_logit,
                     "n": int(m.sum()), "n_pos": npos, "reliable": bool(npos >= min_pos)}
    return out


# ---- core: one (attribute, constraint) run over all codes ----

def run_one(attribute, constraint, value, objective, data, out_dir, min_pos, grid_width):
    import oxonfair
    from oxonfair import group_metrics as gm
    from sklearn.metrics import roc_auc_score

    code_list = data["code_list"]
    gnames = data[attribute]["names"]          # {code_id: group_name}, small groups already dropped
    canon = CANON[attribute]

    # Masking out rows of any subgroup load_data dropped for being too small (code -1), so
    # they never enter the OxonFair fit, the per-group metrics, or the emitted predictions.
    vmask = data[attribute]["val_mask"]
    tmask = data[attribute]["train_mask"]
    gv = data[attribute]["val_code"][vmask]    # (Nval_kept,) int group codes
    gt = data[attribute]["train_code"][tmask]  # (Ntrain_kept,)
    val_hadm = data["val_hadm"][vmask]
    train_hadm = data["train_hadm"][tmask]

    obj_metric = gm.f1 if str(objective).lower() == "f1" else gm.accuracy
    con_metric = resolve_constraint(constraint, gm)

    per_code, val_rows, train_rows = {}, [], []
    n_fit_fail = 0
    t0 = time.time()
    for j, code in enumerate(code_list):
        y_val, p_val = data["y_val"][vmask, j], data["p_val"][vmask, j]
        y_train, p_train = data["y_train"][tmask, j], data["p_train"][tmask, j]
        z_val, z_train = logit(p_val), logit(p_train)
        orig_val = (p_val >= 0.5).astype(int)

        auc = float(roc_auc_score(y_val, p_val)) if len(np.unique(y_val)) > 1 else float("nan")

        fit_failed = False
        no_solution = False     # OxonFair couldn't satisfy the constraint within tolerance for this code
        try:
            score = z_val.reshape(-1, 1)
            fp = oxonfair.DeepFairPredictor(y_val, score, gv, use_actual_groups=True)
            # Capture OxonFair's "No solutions satisfy the constraint" notice (emitted via
            # warnings and/or stderr during fit) so we can flag it per code instead of losing it.
            buf = io.StringIO()
            with warnings.catch_warnings(record=True) as wlist, redirect_stderr(buf):
                warnings.simplefilter("always")
                if grid_width:
                    fp.fit(obj_metric, con_metric, value, grid_width=grid_width)
                else:
                    fp.fit(obj_metric, con_metric, value)
            captured = buf.getvalue() + " ".join(str(w.message) for w in wlist)
            if "satisfy the constraint" in captured.lower() or "no solution" in captured.lower():
                no_solution = True
            if buf.getvalue().strip():
                sys.stderr.write(buf.getvalue())   # preserve OxonFair's console output
            fair_val = np.asarray(fp.predict(oxonfair.DeepDataDict(y_val, score, gv))).astype(int).ravel()
            fair_train = np.asarray(
                fp.predict(oxonfair.DeepDataDict(y_train, z_train.reshape(-1, 1), gt))).astype(int).ravel()
        except Exception as e:
            # Degenerate probe/group (e.g. a group with no positives) -> fall back to the
            # raw 0.5 threshold so the run completes; flagged in the JSON.
            fit_failed = True
            n_fit_fail += 1
            print(f"  [{canon}/{constraint}] {code}: fit failed ({type(e).__name__}: {e}); "
                  f"using baseline 0.5", file=sys.stderr)
            fair_val = orig_val.copy()
            fair_train = (p_train >= 0.5).astype(int)

        thr = recover_thresholds(z_val, fair_val, gv, gnames, y_val, min_pos)
        orig_pg = per_group_block(y_val, orig_val, gv, gnames, min_pos)
        fair_pg = per_group_block(y_val, fair_val, gv, gnames, min_pos)
        # Did the achieved fair disparity actually meet the target? (recall_min is a floor
        # >= value; demographic_parity / equal_opportunity are gaps <= value.)
        disp_fair = disparity(fair_pg, constraint)
        if disp_fair is None or (isinstance(disp_fair, float) and math.isnan(disp_fair)):
            satisfied = None
        elif constraint == "recall_min":
            satisfied = bool(disp_fair >= value)
        else:
            satisfied = bool(disp_fair <= value)
        unreliable_groups = [g for g, t in thr.items() if not t.get("reliable")]
        per_code[code] = {
            "auc": auc,
            "fit_failed": fit_failed,
            "oxonfair_no_solution": no_solution,
            "constraint_satisfied": satisfied,
            "unreliable_groups": unreliable_groups,
            "thresholds": thr,
            "original": {"overall": overall_block(y_val, orig_val), "by_group": orig_pg,
                         "disparity": disparity(orig_pg, constraint)},
            "fair": {"overall": overall_block(y_val, fair_val), "by_group": fair_pg,
                     "disparity": disp_fair},
        }

        val_rows.append(pd.DataFrame({"hadm_id": val_hadm, "code": code,
                                      "prob": p_val, "pred": fair_val, "label": y_val.astype(int)}))
        train_rows.append(pd.DataFrame({"hadm_id": train_hadm, "code": code,
                                        "prob": p_train, "pred": fair_train, "label": y_train.astype(int)}))

    # Aggregate: the utility/fairness trade-off averaged over codes
    def mean(key_path):
        vals = []
        for c in per_code.values():
            v = c
            for k in key_path:
                v = v[k]
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                vals.append(v)
        return float(np.mean(vals)) if vals else float("nan")

    n_no_solution = sum(1 for c in per_code.values() if c.get("oxonfair_no_solution"))
    n_satisfied = sum(1 for c in per_code.values() if c.get("constraint_satisfied") is True)
    n_unsatisfied = sum(1 for c in per_code.values() if c.get("constraint_satisfied") is False)
    n_pairs = sum(len(c["thresholds"]) for c in per_code.values())
    n_unreliable_pairs = sum(len(c["unreliable_groups"]) for c in per_code.values())
    aggregate = {
        "mean_f1_original": mean(["original", "overall", "f1"]),
        "mean_f1_fair": mean(["fair", "overall", "f1"]),
        "mean_disparity_original": mean(["original", "disparity"]),
        "mean_disparity_fair": mean(["fair", "disparity"]),
        "n_fit_failed": n_fit_fail,
        # Constraint-satisfaction tracking (OxonFair "no solution" warnings were previously lost)
        "n_codes_oxonfair_no_solution": n_no_solution,
        "n_codes_constraint_satisfied": n_satisfied,
        "n_codes_constraint_unsatisfied": n_unsatisfied,
        "constraint_satisfaction_rate": (n_satisfied / (n_satisfied + n_unsatisfied))
            if (n_satisfied + n_unsatisfied) else float("nan"),
        "n_code_group_pairs": n_pairs,
        "n_unreliable_code_group_pairs": n_unreliable_pairs,
    }

    payload = {
        "teacher_id": data["teacher_id"], "attribute": canon, "constraint": constraint,
        "constraint_value": value, "objective": objective,
        "group_names": list(gnames.values()), "n_codes": len(code_list),
        "min_pos_for_reliable": min_pos,
        "min_group_size": data["min_group_size"],
        "dropped_groups": data[attribute]["dropped"],
        "small_sample_note": (
            "Groups with n_pos < min_pos_for_reliable have too few positives in val for a "
            "reliable per-group threshold (esp. small race/insurance groups x rare codes); "
            "their 'reliable' flag is False. equal_opportunity and recall_min depend on "
            "per-group recall, so they're most affected; demographic_parity needs only group "
            "presence."),
        "aggregate": aggregate,
        "per_code": per_code,
    }

    tag = f"{canon}_{constraint}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"thresholds_{tag}.json").write_text(json.dumps(_clean(payload), indent=2))
    pd.concat(val_rows, ignore_index=True).to_parquet(out_dir / f"predictions_val_{tag}.parquet", index=False)
    pd.concat(train_rows, ignore_index=True).to_parquet(out_dir / f"predictions_train_{tag}.parquet", index=False)

    print(f"[{tag}] codes={len(code_list)} fit_failed={n_fit_fail}  "
          f"mean_f1 {aggregate['mean_f1_original']:.3f}->{aggregate['mean_f1_fair']:.3f}  "
          f"mean_disparity {aggregate['mean_disparity_original']:.3f}->"
          f"{aggregate['mean_disparity_fair']:.3f}  ({time.time()-t0:.0f}s)", file=sys.stderr)
    return tag


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def load_data(args):
    codes = json.load(open(args.codes))
    code_list = [c["icd_code"] for c in codes]
    if args.max_codes:
        code_list = code_list[:args.max_codes]

    probe_dir = Path(args.probes_dir) / args.teacher_id
    val_long = pd.read_parquet(probe_dir / "predictions_val.parquet")
    train_long = pd.read_parquet(probe_dir / "predictions_train.parquet")

    def wide(df):
        piv = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=code_list)
        hadm = np.array([int(h) for h in piv.index])
        return hadm, np.nan_to_num(piv.to_numpy(dtype=np.float32), nan=0.0)

    val_hadm, p_val = wide(val_long)
    train_hadm, p_train = wide(train_long)

    cohort = pd.read_parquet(args.cohort)
    label_of = {int(h): np.array(v, dtype=np.int8) for h, v in zip(cohort["hadm_id"], cohort["label_vector"])}
    keep = [j for j, c in enumerate(json.load(open(args.codes))) if c["icd_code"] in code_list]
    y_val = np.array([label_of[h][keep] for h in val_hadm], dtype=np.int8)
    y_train = np.array([label_of[h][keep] for h in train_hadm], dtype=np.int8)

    data = {"teacher_id": args.teacher_id, "code_list": code_list,
            "val_hadm": val_hadm, "train_hadm": train_hadm,
            "p_val": p_val, "p_train": p_train, "y_val": y_val, "y_train": y_train,
            "min_group_size": args.min_group_size}

    # Pre-factorize each attribute's groups with a single global mapping so val and train
    # thresholds are keyed consistently. Dropping subgroups too small to support a reliable
    # per-group threshold -- e.g. language 'Unknown' (~4 in val), which is missing-data rather
    # than a real cohort. Sizing on val since that's what OxonFair fits on; a dropped group's
    # rows get code -1 so run_one can mask them out of the fit, metrics, and predictions.
    for attribute in ALL_ATTRIBUTES:
        vals = attr_values(cohort, attribute)
        val_counts = Counter(vals[h] for h in val_hadm)
        uniq = sorted(set(vals.values()))
        kept = [g for g in uniq if val_counts.get(g, 0) >= args.min_group_size]
        dropped = {g: int(val_counts.get(g, 0)) for g in uniq if g not in kept}
        code_of = {name: i for i, name in enumerate(kept)}
        names = {i: name for name, i in code_of.items()}
        val_code = np.array([code_of.get(vals[h], -1) for h in val_hadm], dtype=np.int64)
        train_code = np.array([code_of.get(vals[h], -1) for h in train_hadm], dtype=np.int64)
        data[attribute] = {
            "names": names,
            "val_code": val_code,
            "train_code": train_code,
            "val_mask": val_code >= 0,
            "train_mask": train_code >= 0,
            "dropped": dropped,
        }
    return data


def run(args):
    data = load_data(args)
    out_dir = Path(args.out_dir) / args.teacher_id

    if args.all:
        combos = [(a, c, args_value(args, c)) for a in ALL_ATTRIBUTES for c in ALL_CONSTRAINTS]
    else:
        attribute = args.attribute
        if attribute not in ATTRIBUTES:
            sys.exit(f"--attribute must be one of {ALL_ATTRIBUTES} (got {attribute})")
        value = args.threshold if args.threshold is not None else CONSTRAINT_DEFAULT[args.constraint]
        combos = [(attribute, args.constraint, value)]

    tags = []
    for attribute, constraint, value in combos:
        tags.append(run_one(attribute, constraint, value, args.objective, data, out_dir,
                            args.min_pos, args.grid_width))

    print("=" * 64)
    print(f"fair_probes done: {len(tags)} setting(s) -> {out_dir}")
    return tags, out_dir


def args_value(args, constraint):
    override = {"demographic_parity": args.dp_threshold, "equal_opportunity": args.eo_threshold,
               "recall_min": args.recall_min, "f1_diff": args.f1_diff_threshold}[constraint]
    return override if override is not None else CONSTRAINT_DEFAULT[constraint]


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--probes-dir", default=DEFAULT_PROBES_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--attribute", default="race", help=f"one of {ALL_ATTRIBUTES}")
    ap.add_argument("--constraint", default="demographic_parity", choices=ALL_CONSTRAINTS)
    ap.add_argument("--threshold", type=float, default=None,
                    help="constraint value (default: 0.02 DP/EO, 0.5 recall_min)")
    ap.add_argument("--objective", default="F1", choices=["F1", "f1", "accuracy"],
                    help="OxonFair fit objective; F1 (default) is robust on the imbalanced codes")
    ap.add_argument("--all", action="store_true", help="run all attributes x all constraints")
    ap.add_argument("--dp-threshold", type=float, default=None, help="--all override for demographic_parity")
    ap.add_argument("--eo-threshold", type=float, default=None, help="--all override for equal_opportunity")
    ap.add_argument("--recall-min", type=float, default=None, help="--all override for recall_min floor")
    ap.add_argument("--f1-diff-threshold", type=float, default=None, help="--all override for f1_diff")
    ap.add_argument("--min-pos", type=int, default=10, help="min group positives for a 'reliable' threshold")
    ap.add_argument("--min-group-size", type=int, default=100,
                    help="drop a subgroup (per attribute) if its val count is below this; "
                         "filters missing-data groups like language 'Unknown'")
    ap.add_argument("--grid-width", type=int, default=0, help="OxonFair grid width (0 = library default)")
    ap.add_argument("--max-codes", type=int, default=0, help="cap codes (debug; 0=all)")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

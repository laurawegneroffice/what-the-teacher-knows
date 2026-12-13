"""Apply OxonFair to a trained student's predictions.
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

GROUP_COL = {
    "race": "race_group",
    "insurance_group": "insurance_group",
    "age_bucket": "age_bin",
    "language": "language_group",
}
CANON = {"race": "race", "insurance_group": "insurance_group",
         "age_bucket": "age_bucket", "language": "language"}

ALL_ATTRIBUTES = ["race", "insurance_group", "age_bucket", "language"]
ALL_CONSTRAINTS = ["demographic_parity", "equal_opportunity", "recall_min", "f1_diff"]
CONSTRAINT_DEFAULT = {"demographic_parity": 0.02, "equal_opportunity": 0.02,
                      "recall_min": 0.5, "f1_diff": 0.02}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    if z == float("inf"): return 1.0
    if z == float("-inf"): return 0.0
    if math.isnan(z): return float("nan")
    return 1.0 / (1.0 + math.exp(-z))


def resolve_constraint(name, gm):
    if name == "f1_diff": return gm.f1.diff
    if name == "demographic_parity": return gm.demographic_parity
    if name == "equal_opportunity": return getattr(gm, "equal_opportunity", gm.recall.diff)
    if name == "recall_min": return gm.recall.min
    raise ValueError(f"unknown constraint {name}")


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
        if not m.any(): continue
        f1, pr, re = _f1_pr_re(y[m], pred[m])
        npos = int(y[m].sum())
        out[name] = {"n": int(m.sum()), "n_pos": npos, "ppr": float(pred[m].mean()),
                     "f1": f1, "precision": pr, "recall": re,
                     "reliable": bool(npos >= min_pos)}
    return out


def disparity(per_group, constraint):
    if constraint == "demographic_parity":
        pprs = [b["ppr"] for b in per_group.values()]
        return max(pprs) - min(pprs) if len(pprs) > 1 else 0.0
    # f1_diff targets the per-group F1 gap. Before this branch existed the function fell
    # through to min(recall) for f1_diff, so an f1_diff run recorded a recall floor as its
    # "disparity" and its constraint_satisfied flag asked whether that floor was <= 0.02.
    #
    # RERUN NOTE: this only changes what gets RECORDED. Both disparity() call sites sit after
    # the OxonFair fit and after fair_val/fair_test are computed, and nothing downstream reads
    # the recorded value back, so re-running fair_student_pathb.py from scratch reproduces
    # byte-identical predictions_{val,test}_<attr>_<constraint>.parquet files. What changes,
    # for f1_diff configurations only, is the per_code_val / per_code_test "disparity" and
    # "constraint_satisfied" fields and the aggregate mean_disparity_* /
    # n_codes_constraint_satisfied fields in thresholds_<attr>_f1_diff.json -- which become
    # correct. pathb_bootstrap_and_generalization.py documents the old behaviour in its own
    # output notes; that caveat no longer applies to JSONs regenerated after this fix.
    #
    # No positives filter here, matching demographic_parity and fair_probes.disparity().
    if constraint == "f1_diff":
        f1s = [b["f1"] for b in per_group.values()]
        return max(f1s) - min(f1s) if len(f1s) > 1 else 0.0
    recalls = [b["recall"] for b in per_group.values() if b["n_pos"] > 0]
    if not recalls: return float("nan")
    if constraint == "equal_opportunity":
        return max(recalls) - min(recalls)
    return min(recalls)


def recover_thresholds(z, pred, gcode, names, y, min_pos):
    out = {}
    for cid, name in names.items():
        m = gcode == cid
        if not m.any(): continue
        zz, pp = z[m], pred[m]
        pos, neg = zz[pp == 1], zz[pp == 0]
        if len(pos) and len(neg):
            thr_logit = float((pos.min() + neg.max()) / 2)
        elif len(pos):
            thr_logit = float("-inf")
        elif len(neg):
            thr_logit = float("inf")
        else:
            thr_logit = float("nan")
        npos = int(y[m].sum())
        out[name] = {"threshold_prob": sigmoid(thr_logit), "threshold_logit": thr_logit,
                     "n": int(m.sum()), "n_pos": npos, "reliable": bool(npos >= min_pos)}
    return out


def load_split(path, code_list, group_col_map, min_group_size, val_group_names=None):
    """Load one split (val or test); returns matrices and group codes per attribute.

    val_group_names: optional dict {attribute: {name: int_code}} from a prior split, to
    reuse the exact same group→code mapping. Used so test uses the SAME mapping as val.
    """
    df = pd.read_parquet(path)
    print(f"Loaded {len(df)} rows from {path}", file=sys.stderr)

    p = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=code_list)
    y = df.pivot_table(index="hadm_id", columns="code", values="label").reindex(columns=code_list)
    hadm = np.array([int(h) for h in p.index])
    p = np.nan_to_num(p.to_numpy(dtype=np.float32), nan=0.0)
    y = np.nan_to_num(y.to_numpy(dtype=np.int8), nan=0)

    admin_df = df.drop_duplicates("hadm_id").set_index("hadm_id")

    per_attr = {}
    for attribute in ALL_ATTRIBUTES:
        col = group_col_map[attribute]
        if col not in admin_df.columns:
            sys.exit(f"attribute column '{col}' missing from input parquet")
        vals = admin_df[col].to_dict()
        counts = Counter(vals[h] for h in hadm)

        if val_group_names is None:
            # First (val) load: decide which groups to keep
            uniq = sorted(set(vals.values()))
            kept = [g for g in uniq if counts.get(g, 0) >= min_group_size]
            dropped = {g: int(counts.get(g, 0)) for g in uniq if g not in kept}
            code_of = {name: i for i, name in enumerate(kept)}
        else:
            # Test load: reuse val's mapping so codes align
            code_of = val_group_names[attribute]
            dropped = {g: int(counts.get(g, 0)) for g in set(vals.values()) if g not in code_of}

        names = {i: name for name, i in code_of.items()}
        codes = np.array([code_of.get(vals[h], -1) for h in hadm], dtype=np.int64)
        per_attr[attribute] = {"names": names, "codes": codes, "mask": codes >= 0,
                               "dropped": dropped, "code_of": code_of}
        print(f"  {attribute}: kept {list(code_of)}, dropped {dropped}", file=sys.stderr)

    return {"hadm": hadm, "p": p, "y": y, "per_attr": per_attr}


def load_data(args):
    codes = json.load(open(args.codes))
    code_list = [c["icd_code"] for c in codes]
    if args.max_codes:
        code_list = code_list[:args.max_codes]

    val = load_split(args.val_predictions, code_list, GROUP_COL, args.min_group_size)
    # Reuse val's group name→code mapping so test aligns
    val_group_names = {a: val["per_attr"][a]["code_of"] for a in ALL_ATTRIBUTES}

    test = None
    if args.test_predictions:
        test = load_split(args.test_predictions, code_list, GROUP_COL,
                          args.min_group_size, val_group_names=val_group_names)

    return {"student_id": args.student_id, "code_list": code_list,
            "min_group_size": args.min_group_size, "val": val, "test": test}


def apply_thresholds_to_split(split, attribute, fitted_predictor, code_list):
    """Apply already-fitted per-group thresholds (via the OxonFair predictor) to a split.

    Returns fair binary predictions per code, shape (N_admin_kept, N_codes).
    """
    import oxonfair
    per_attr = split["per_attr"][attribute]
    mask = per_attr["mask"]
    codes_g = per_attr["codes"][mask]

    fair_preds = np.zeros((mask.sum(), len(code_list)), dtype=np.int8)
    # We need to re-invoke predict for each code with the fitted predictor.
    # But OxonFair predictors are per-code. So this function is called per code.
    # (See run_one for how we handle this.)
    raise NotImplementedError("apply per-code inside run_one loop instead")


def run_one(attribute, constraint, value, objective, data, out_dir, min_pos, grid_width):
    import oxonfair
    from oxonfair import group_metrics as gm
    from sklearn.metrics import roc_auc_score

    code_list = data["code_list"]
    val = data["val"]
    test = data["test"]

    gnames_val = val["per_attr"][attribute]["names"]
    canon = CANON[attribute]

    vmask = val["per_attr"][attribute]["mask"]
    gv = val["per_attr"][attribute]["codes"][vmask]
    val_hadm = val["hadm"][vmask]

    if test is not None:
        tmask = test["per_attr"][attribute]["mask"]
        gt = test["per_attr"][attribute]["codes"][tmask]
        test_hadm = test["hadm"][tmask]
        gnames_test = test["per_attr"][attribute]["names"]

    obj_metric = gm.f1 if str(objective).lower() == "f1" else gm.accuracy
    con_metric = resolve_constraint(constraint, gm)

    per_code_val, per_code_test = {}, {}
    val_rows, test_rows = [], []
    n_fit_fail = 0
    t0 = time.time()

    for j, code in enumerate(code_list):
        y_val, p_val = val["y"][vmask, j], val["p"][vmask, j]
        z_val = logit(p_val)
        orig_val = (p_val >= 0.5).astype(int)
        auc_val = float(roc_auc_score(y_val, p_val)) if len(np.unique(y_val)) > 1 else float("nan")

        if test is not None:
            y_test, p_test = test["y"][tmask, j], test["p"][tmask, j]
            z_test = logit(p_test)
            orig_test = (p_test >= 0.5).astype(int)
            auc_test = float(roc_auc_score(y_test, p_test)) if len(np.unique(y_test)) > 1 else float("nan")

        fit_failed = False
        no_solution = False
        try:
            score_val = z_val.reshape(-1, 1)
            fp = oxonfair.DeepFairPredictor(y_val, score_val, gv, use_actual_groups=True)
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
                sys.stderr.write(buf.getvalue())

            fair_val = np.asarray(
                fp.predict(oxonfair.DeepDataDict(y_val, score_val, gv))).astype(int).ravel()

            if test is not None:
                score_test = z_test.reshape(-1, 1)
                fair_test = np.asarray(
                    fp.predict(oxonfair.DeepDataDict(y_test, score_test, gt))).astype(int).ravel()
        except Exception as e:
            fit_failed = True
            n_fit_fail += 1
            print(f"  [{canon}/{constraint}] {code}: fit failed ({type(e).__name__}: {e}); "
                  f"using baseline 0.5", file=sys.stderr)
            fair_val = orig_val.copy()
            if test is not None:
                fair_test = orig_test.copy()

        # Per-code val block
        thr_val = recover_thresholds(z_val, fair_val, gv, gnames_val, y_val, min_pos)
        orig_pg_val = per_group_block(y_val, orig_val, gv, gnames_val, min_pos)
        fair_pg_val = per_group_block(y_val, fair_val, gv, gnames_val, min_pos)
        disp_fair_val = disparity(fair_pg_val, constraint)
        if disp_fair_val is None or (isinstance(disp_fair_val, float) and math.isnan(disp_fair_val)):
            satisfied_val = None
        elif constraint == "recall_min":
            satisfied_val = bool(disp_fair_val >= value)
        else:
            satisfied_val = bool(disp_fair_val <= value)

        per_code_val[code] = {
            "auc": auc_val, "fit_failed": fit_failed, "oxonfair_no_solution": no_solution,
            "constraint_satisfied": satisfied_val,
            "unreliable_groups": [g for g, t in thr_val.items() if not t.get("reliable")],
            "thresholds": thr_val,
            "original": {"overall": overall_block(y_val, orig_val), "by_group": orig_pg_val,
                         "disparity": disparity(orig_pg_val, constraint)},
            "fair": {"overall": overall_block(y_val, fair_val), "by_group": fair_pg_val,
                     "disparity": disp_fair_val},
        }
        val_rows.append(pd.DataFrame({"hadm_id": val_hadm, "code": code,
                                      "prob": p_val, "pred": fair_val, "label": y_val.astype(int)}))

        # Per-code test block (if test provided)
        if test is not None:
            orig_pg_test = per_group_block(y_test, orig_test, gt, gnames_test, min_pos)
            fair_pg_test = per_group_block(y_test, fair_test, gt, gnames_test, min_pos)
            disp_fair_test = disparity(fair_pg_test, constraint)
            if disp_fair_test is None or (isinstance(disp_fair_test, float) and math.isnan(disp_fair_test)):
                satisfied_test = None
            elif constraint == "recall_min":
                satisfied_test = bool(disp_fair_test >= value)
            else:
                satisfied_test = bool(disp_fair_test <= value)

            per_code_test[code] = {
                "auc": auc_test,
                "constraint_satisfied": satisfied_test,
                "original": {"overall": overall_block(y_test, orig_test), "by_group": orig_pg_test,
                             "disparity": disparity(orig_pg_test, constraint)},
                "fair": {"overall": overall_block(y_test, fair_test), "by_group": fair_pg_test,
                         "disparity": disp_fair_test},
            }
            test_rows.append(pd.DataFrame({"hadm_id": test_hadm, "code": code,
                                           "prob": p_test, "pred": fair_test, "label": y_test.astype(int)}))

    def mean(container, key_path):
        vals = []
        for c in container.values():
            v = c
            for k in key_path:
                if k not in v: v = None; break
                v = v[k]
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                vals.append(v)
        return float(np.mean(vals)) if vals else float("nan")

    def build_aggregate(container):
        n_no_solution = sum(1 for c in container.values() if c.get("oxonfair_no_solution"))
        n_satisfied = sum(1 for c in container.values() if c.get("constraint_satisfied") is True)
        n_unsatisfied = sum(1 for c in container.values() if c.get("constraint_satisfied") is False)
        return {
            "mean_f1_original": mean(container, ["original", "overall", "f1"]),
            "mean_f1_fair": mean(container, ["fair", "overall", "f1"]),
            "mean_disparity_original": mean(container, ["original", "disparity"]),
            "mean_disparity_fair": mean(container, ["fair", "disparity"]),
            "n_codes_oxonfair_no_solution": n_no_solution,
            "n_codes_constraint_satisfied": n_satisfied,
            "n_codes_constraint_unsatisfied": n_unsatisfied,
            "constraint_satisfaction_rate": (n_satisfied / (n_satisfied + n_unsatisfied))
                if (n_satisfied + n_unsatisfied) else float("nan"),
        }

    val_agg = build_aggregate(per_code_val)
    val_agg["n_fit_failed"] = n_fit_fail
    test_agg = build_aggregate(per_code_test) if test is not None else None

    payload = {
        "student_id": data["student_id"], "attribute": canon, "constraint": constraint,
        "constraint_value": value, "objective": objective,
        "group_names": list(gnames_val.values()), "n_codes": len(code_list),
        "min_pos_for_reliable": min_pos, "min_group_size": data["min_group_size"],
        "dropped_groups_val": val["per_attr"][attribute]["dropped"],
        "dropped_groups_test": test["per_attr"][attribute]["dropped"] if test is not None else None,
        "aggregate_val": val_agg,
        "aggregate_test": test_agg,
        "per_code_val": per_code_val,
        "per_code_test": per_code_test if test is not None else None,
    }

    tag = f"{canon}_{constraint}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"thresholds_{tag}.json").write_text(json.dumps(_clean(payload), indent=2))
    pd.concat(val_rows, ignore_index=True).to_parquet(
        out_dir / f"predictions_val_{tag}.parquet", index=False)
    if test is not None:
        pd.concat(test_rows, ignore_index=True).to_parquet(
            out_dir / f"predictions_test_{tag}.parquet", index=False)

    val_msg = (f"val: f1 {val_agg['mean_f1_original']:.3f}->{val_agg['mean_f1_fair']:.3f}  "
               f"disp {val_agg['mean_disparity_original']:.3f}->{val_agg['mean_disparity_fair']:.3f}")
    test_msg = ""
    if test_agg:
        test_msg = (f"  test: f1 {test_agg['mean_f1_original']:.3f}->{test_agg['mean_f1_fair']:.3f}  "
                    f"disp {test_agg['mean_disparity_original']:.3f}->{test_agg['mean_disparity_fair']:.3f}")
    print(f"[{tag}] codes={len(code_list)} fit_failed={n_fit_fail}  {val_msg}{test_msg}  "
          f"({time.time()-t0:.0f}s)", file=sys.stderr)
    return tag


def _clean(obj):
    if isinstance(obj, dict): return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list): return [_clean(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj): return None
    return obj


def args_value(args, constraint):
    override = {"demographic_parity": args.dp_threshold,
                "equal_opportunity": args.eo_threshold,
                "recall_min": args.recall_min,
                "f1_diff": args.f1_diff_threshold}[constraint]
    return override if override is not None else CONSTRAINT_DEFAULT[constraint]


def run(args):
    data = load_data(args)
    out_dir = Path(args.out_dir) / args.student_id

    if args.all:
        combos = [(a, c, args_value(args, c)) for a in ALL_ATTRIBUTES for c in ALL_CONSTRAINTS]
    else:
        combos = [(args.attribute, args.constraint,
                   args.threshold if args.threshold is not None else CONSTRAINT_DEFAULT[args.constraint])]

    tags = []
    for attribute, constraint, value in combos:
        tags.append(run_one(attribute, constraint, value, args.objective, data, out_dir,
                            args.min_pos, args.grid_width))
    print("=" * 64)
    print(f"path_b done: {len(tags)} setting(s) -> {out_dir}")
    return tags, out_dir


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-predictions", required=True)
    ap.add_argument("--test-predictions", default="",
                    help="if set, apply fitted thresholds to test predictions too")
    ap.add_argument("--student-id", default="primary")
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--out-dir", default=SCRATCH_ROOT + "/fair_student_pathb")
    ap.add_argument("--attribute", default="race", help=f"one of {ALL_ATTRIBUTES}")
    ap.add_argument("--constraint", default="demographic_parity", choices=ALL_CONSTRAINTS)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--objective", default="F1", choices=["F1", "f1", "accuracy"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dp-threshold", type=float, default=None)
    ap.add_argument("--eo-threshold", type=float, default=None)
    ap.add_argument("--recall-min", type=float, default=None)
    ap.add_argument("--f1-diff-threshold", type=float, default=None)
    ap.add_argument("--min-pos", type=int, default=10)
    ap.add_argument("--min-group-size", type=int, default=100)
    ap.add_argument("--grid-width", type=int, default=0)
    ap.add_argument("--max-codes", type=int, default=0)
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

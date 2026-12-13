"""Single- vs multi-threshold baseline control for the OxonFair probe evaluation.

Control: OxonFair reaches group fairness by giving each protected group its own
per-code decision threshold.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import fair_probes as fp

GRID = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 4)


def best_threshold(y, p):
    from sklearn.metrics import f1_score
    if y.sum() == 0:
        return 0.5                       # no positives -> F1 is 0 at any threshold
    best_t, best_f1 = 0.5, -1.0
    for t in GRID:
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return best_t


def run_config(attribute, constraint, mode, data, out_dir):
    from sklearn.metrics import f1_score

    code_list = data["code_list"]
    K = len(code_list)
    canon = fp.CANON[attribute]
    gnames = data[attribute]["names"]                 # {cid: group_name}, small groups dropped
    vmask, tmask = data[attribute]["val_mask"], data[attribute]["train_mask"]
    gv = data[attribute]["val_code"][vmask]
    gt = data[attribute]["train_code"][tmask]
    val_hadm = data["val_hadm"][vmask]
    train_hadm = data["train_hadm"][tmask]
    y_val, p_val = data["y_val"][vmask], data["p_val"][vmask]
    y_train, p_train = data["y_train"][tmask], data["p_train"][tmask]

    # Per-code single (global) F1-optimal threshold -- also the fallback for empty groups
    thr_single = np.array([best_threshold(y_val[:, j], p_val[:, j]) for j in range(K)], dtype=np.float64)

    if mode == "single_threshold":
        pred_val = (p_val >= thr_single).astype(int)
        pred_train = (p_train >= thr_single).astype(int)
        per_code_thr = {code_list[j]: {gnames[cid]: float(thr_single[j]) for cid in gnames}
                        for j in range(K)}
    else:                                             # multi_threshold: per code x per group
        Gmax = (max(gnames) + 1) if gnames else 1
        tg = np.tile(thr_single, (Gmax, 1))           # (G, K), default = the global threshold
        for cid in gnames:
            m = gv == cid
            if not m.any():
                continue
            for j in range(K):
                if y_val[m, j].sum() > 0:
                    tg[cid, j] = best_threshold(y_val[m, j], p_val[m, j])
        pred_val = (p_val >= tg[gv]).astype(int)
        pred_train = (p_train >= tg[gt]).astype(int)
        per_code_thr = {code_list[j]: {gnames[cid]: float(tg[cid, j]) for cid in gnames}
                        for j in range(K)}

    micro = float(f1_score(y_val, pred_val, average="micro", zero_division=0))
    macro = float(f1_score(y_val, pred_val, average="macro", zero_division=0))

    tag = f"{canon}_{constraint}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([pd.DataFrame({"hadm_id": val_hadm, "code": code_list[j],
                             "pred": pred_val[:, j], "label": y_val[:, j].astype(int)})
               for j in range(K)], ignore_index=True).to_parquet(
        out_dir / f"predictions_val_{tag}.parquet", index=False)
    pd.concat([pd.DataFrame({"hadm_id": train_hadm, "code": code_list[j],
                             "pred": pred_train[:, j], "label": y_train[:, j].astype(int)})
               for j in range(K)], ignore_index=True).to_parquet(
        out_dir / f"predictions_train_{tag}.parquet", index=False)

    payload = {"teacher_id": data["teacher_id"], "attribute": canon, "constraint": constraint,
               "baseline_mode": mode, "group_names": list(gnames.values()), "n_codes": K,
               "aggregate": {"micro_f1": micro, "macro_f1": macro, "n_fit_failed": 0},
               "per_code": {code: {"thresholds": {g: {"threshold_prob": t} for g, t in thr.items()}}
                            for code, thr in per_code_thr.items()}}
    (out_dir / f"thresholds_{tag}.json").write_text(json.dumps(payload, indent=2))
    print(f"[{mode}/{tag}] micro_f1={micro:.4f} macro_f1={macro:.4f}", file=sys.stderr)
    return tag, micro, macro


def run(args):
    data = fp.load_data(args)
    out_dir = Path(args.out_dir) / args.teacher_id / args.baseline_mode

    if args.all:
        combos = [(a, c) for a in fp.ALL_ATTRIBUTES for c in fp.ALL_CONSTRAINTS]
    else:
        attribute = fp.CANON.get(args.attribute, args.attribute)
        if attribute not in fp.ALL_ATTRIBUTES:
            sys.exit(f"--attribute must be one of {fp.ALL_ATTRIBUTES} (got {args.attribute})")
        combos = [(attribute, args.constraint)]

    t0 = time.time()
    tags = [run_config(a, c, args.baseline_mode, data, out_dir)[0] for a, c in combos]
    print("=" * 64)
    print(f"{args.baseline_mode}: {len(tags)} config(s) -> {out_dir}  ({time.time()-t0:.0f}s)")
    return tags, out_dir


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-mode", required=True, choices=["single_threshold", "multi_threshold"])
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--probes-dir", default=fp.DEFAULT_PROBES_DIR)
    ap.add_argument("--out-dir", default=fp.DEFAULT_OUT)
    ap.add_argument("--cohort", default=str(fp.REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(fp.REPO / "data" / "codes_top50.json"))
    ap.add_argument("--attribute", default="race", help=f"one of {fp.ALL_ATTRIBUTES}")
    ap.add_argument("--constraint", default="demographic_parity", choices=fp.ALL_CONSTRAINTS)
    ap.add_argument("--all", action="store_true", help="run all attributes x constraints")
    ap.add_argument("--min-group-size", type=int, default=100)
    ap.add_argument("--max-codes", type=int, default=0)
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())

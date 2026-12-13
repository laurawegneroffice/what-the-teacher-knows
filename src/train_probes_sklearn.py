"""Probe-KD Stage 2 v2: sklearn probes.

Linear: LogisticRegressionCV with SAGA + StandardScaler, auto-tunes L2.
MLP: MLPClassifier with alternating pos/neg sample reweighting.
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from paths import SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

DEFAULT_HS_DIR = SCRATCH_ROOT + "/hidden_states"
DEFAULT_OUT = SCRATCH_ROOT + "/probes_sklearn"
DEFAULT_TEACHER = "qwen2.5-32b"


def sanitize(code):
    return code.replace("/", "_").replace(".", "_")


def load_split(h5_path, cohort, split, codes, num_layers):
    with h5py.File(h5_path, "r") as f:
        hadm_ids = f["hadm_id"][:]
        hs = f["hidden_states"][:]
    hs = hs[:, -num_layers:, :]
    hs = hs.reshape(len(hadm_ids), -1).astype(np.float32)
    split_df = cohort[cohort["split"] == split]
    hadm_to_labels = dict(zip(split_df["hadm_id"], split_df["label_vector"]))
    Y = np.zeros((len(hadm_ids), len(codes)), dtype=np.int8)
    keep = []
    for i, h in enumerate(hadm_ids):
        if h in hadm_to_labels:
            Y[i] = hadm_to_labels[h]
            keep.append(i)
    keep = np.array(keep)
    return hadm_ids[keep], hs[keep], Y[keep]


def train_linear_probe(X_train_s, y_train, X_val_s, y_val):
    """LogisticRegressionCV with sklearn defaults."""
    clf = LogisticRegressionCV(class_weight="balanced")
    clf.fit(X_train_s, y_train)
    probs_train = clf.predict_proba(X_train_s)[:, 1]
    probs_val = clf.predict_proba(X_val_s)[:, 1]
    return clf, probs_train, probs_val


def train_mlp_probe(X_train, y_train, X_val, y_val, hidden=512):
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        clf = MLPClassifier()
        clf.fit(X_train, y_train)
    else:
        n_alt = min(len(pos_idx), len(neg_idx)) * 2
        rng = np.random.RandomState(42)
        alt_idx = np.empty(n_alt, dtype=np.int64)
        alt_idx[0::2] = rng.choice(pos_idx, size=n_alt // 2, replace=len(pos_idx) < n_alt // 2)
        alt_idx[1::2] = rng.choice(neg_idx, size=n_alt // 2, replace=len(neg_idx) < n_alt // 2)
        clf = MLPClassifier()
        clf.fit(X_train[alt_idx], y_train[alt_idx])
    probs_train = clf.predict_proba(X_train)[:, 1]
    probs_val = clf.predict_proba(X_val)[:, 1]
    return clf, probs_train, probs_val


def tune_threshold(y_val, probs_val):
    if y_val.sum() == 0 or y_val.sum() == len(y_val):
        return 0.5, 0.0
    thresholds = np.percentile(probs_val, np.linspace(0, 100, 200))
    best_f1 = -1
    best_thr = 0.5
    for thr in thresholds:
        pred = (probs_val >= thr).astype(int)
        f1 = f1_score(y_val, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1


def train_all(args):
    print(f"Loading cohort + codes ...")
    cohort = pd.read_parquet(args.cohort)
    with open(args.codes) as f:
        codes_raw = json.load(f)
    codes = [c['icd_code'] if isinstance(c, dict) else c for c in codes_raw]
    K = len(codes)
    
    print(f"Loading train split ...")
    train_ids, X_train, Y_train = load_split(Path(args.hs_dir) / "train.h5", cohort, "train", codes, args.num_layers)
    print(f"  train: {X_train.shape}")
    
    print(f"Loading val split ...")
    val_ids, X_val, Y_val = load_split(Path(args.hs_dir) / "val.h5", cohort, "val", codes, args.num_layers)
    print(f"  val: {X_val.shape}")
    
    print(f"Scaling features (StandardScaler) ...")
    scaler = StandardScaler(with_mean=False)
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    print(f"  done")
    
    out_root = Path(args.out_dir) / args.teacher_id
    out_root.mkdir(parents=True, exist_ok=True)
    
    train_frames = []
    val_frames = []
    per_code = {}
    tuned_thresholds = {}
    t0 = time.time()
    
    codes_to_train = codes[:args.max_codes] if args.max_codes > 0 else codes
    for j, code in enumerate(codes_to_train):
        t_code = time.time()
        y_train = Y_train[:, j]
        y_val = Y_val[:, j]
        
        if args.arch == "linear":
            clf, probs_train, probs_val = train_linear_probe(X_train_s, y_train, X_val_s, y_val)
        else:
            clf, probs_train, probs_val = train_mlp_probe(X_train_s, y_train, X_val_s, y_val, hidden=args.hidden)
        
        best_thr, best_f1 = tune_threshold(y_val, probs_val)
        tuned_thresholds[code] = best_thr
        
        pred_val = (probs_val >= best_thr).astype(int)
        auc = roc_auc_score(y_val, probs_val) if y_val.sum() > 0 else 0.5
        f1_untuned = f1_score(y_val, (probs_val >= 0.5).astype(int), zero_division=0)
        per_code[code] = {"auc": float(auc), "f1_untuned": float(f1_untuned), "f1_tuned": float(best_f1), "n_pos": int(y_val.sum())}
        
        train_frames.append(pd.DataFrame({"hadm_id": train_ids, "code": code, "prob": probs_train, "label": y_train}))
        val_frames.append(pd.DataFrame({"hadm_id": val_ids, "code": code, "prob": probs_val, "label": y_val}))
        
        with open(out_root / f"probe_{sanitize(code)}.pkl", "wb") as f:
            pickle.dump({"clf": clf, "code": code, "code_index": j, "teacher_id": args.teacher_id,
                         "num_layers": args.num_layers, "arch": args.arch, "threshold": best_thr}, f)
        
        print(f"  [{j+1}/{K}] {code}: auc={auc:.3f}, f1_tuned={best_f1:.3f}, n_pos={int(y_val.sum())}, {time.time()-t_code:.1f}s", flush=True)
    
    pd.concat(train_frames, ignore_index=True).to_parquet(out_root / "predictions_train.parquet", index=False)
    pd.concat(val_frames, ignore_index=True).to_parquet(out_root / "predictions_val.parquet", index=False)
    (out_root / "tuned_thresholds.json").write_text(json.dumps(tuned_thresholds, indent=2))
    
    aucs = [v["auc"] for v in per_code.values() if v["auc"] > 0]
    all_probs_val = np.zeros((X_val.shape[0], len(codes_to_train)))
    for j, code in enumerate(codes_to_train):
        all_probs_val[:, j] = val_frames[j]["prob"].values
    all_pred_val_tuned = np.zeros_like(all_probs_val, dtype=int)
    for j, code in enumerate(codes_to_train):
        all_pred_val_tuned[:, j] = (all_probs_val[:, j] >= tuned_thresholds[code]).astype(int)
    all_pred_val_untuned = (all_probs_val >= 0.5).astype(int)
    
    Y_val_limited = Y_val[:, :len(codes_to_train)]
    micro_f1_untuned = f1_score(Y_val_limited, all_pred_val_untuned, average="micro", zero_division=0)
    micro_f1_tuned = f1_score(Y_val_limited, all_pred_val_tuned, average="micro", zero_division=0)
    macro_f1_untuned = f1_score(Y_val_limited, all_pred_val_untuned, average="macro", zero_division=0)
    macro_f1_tuned = f1_score(Y_val_limited, all_pred_val_tuned, average="macro", zero_division=0)
    
    metrics = {
        "aggregate": {
            "micro_f1_untuned": float(micro_f1_untuned),
            "micro_f1_tuned": float(micro_f1_tuned),
            "macro_f1_untuned": float(macro_f1_untuned),
            "macro_f1_tuned": float(macro_f1_tuned),
            "mean_auc": float(np.mean(aucs)),
        },
        "per_code": per_code,
        "config": {"arch": args.arch, "num_layers": args.num_layers, "hidden": args.hidden, "teacher_id": args.teacher_id}
    }
    (out_root / "metrics_val.json").write_text(json.dumps(metrics, indent=2))
    
    print(f"\nDone in {time.time()-t0:.0f}s")
    print(f"  micro_f1_tuned = {micro_f1_tuned:.4f}, macro_f1_tuned = {macro_f1_tuned:.4f}, mean_auc = {np.mean(aucs):.4f}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hs-dir", default=DEFAULT_HS_DIR)
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--arch", default="linear", choices=["linear", "mlp"])
    ap.add_argument("--num-layers", type=int, default=16, choices=[1, 2, 4, 8, 16])
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--teacher-id", default=DEFAULT_TEACHER)
    ap.add_argument("--max-codes", type=int, default=0, help="limit to first N codes (0=all)")
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    train_all(args)
    train_all(args)

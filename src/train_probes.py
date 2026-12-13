"""Train 50 per-code probes on teacher hidden states.
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from paths import SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent

DEFAULT_HS_DIR = SCRATCH_ROOT + "/hidden_states"
DEFAULT_OUT = SCRATCH_ROOT + "/probes"
DEFAULT_TEACHER = "qwen2.5-32b"
HIDDEN = 512


def build_probe(input_dim, hidden, arch="mlp"):
    import torch.nn as nn
    # single logit out (we apply sigmoid at eval / use BCEWithLogits to train)
    if arch == "linear":
        # linear probe: one linear layer, no hidden layer (architecture-ablation comparison)
        return nn.Sequential(nn.Linear(input_dim, 1))
    # 2-layer MLP with BatchNorm + Dropout for regularization
    return nn.Sequential(
        nn.BatchNorm1d(input_dim),
        nn.Linear(input_dim, hidden),
        nn.BatchNorm1d(hidden),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(hidden, 1),
    )


def sanitize(code):
    return re.sub(r"[^A-Za-z0-9]", "", code)


def load_split(h5_path, cohort, split, codes, limit, num_layers=16):
    """Load one split's (hadm_ids, X[N, num_layers*hidden] fp16, Y[N,50] int8), aligned on hadm_id."""
    frame = cohort[cohort["split"] == split]
    label_of = {int(h): v for h, v in zip(frame["hadm_id"], frame["label_vector"])}

    with h5py.File(h5_path, "r") as f:
        hadm = f["hadm_id"][:]
        n = len(hadm) if not limit else min(limit, len(hadm))
        hadm = hadm[:n]
        hs = f["hidden_states"][:n]  # (n, L_stored, 5120), layers ordered shallow->deep

    stored = hs.shape[1]
    if num_layers > stored:
        sys.exit(f"ERROR: --num-layers {num_layers} exceeds the {stored} layers stored in {h5_path}")
    if num_layers < stored:
        hs = hs[:, -num_layers:, :]     # keep the last (deepest) N layers

    X = hs.reshape(n, -1)
    missing = [int(h) for h in hadm if int(h) not in label_of]
    if missing:
        sys.exit(f"ERROR: {len(missing)} hadm_ids in {h5_path} are not in the {split} "
                 f"cohort split (e.g. {missing[:3]}) -- X/Y can't be aligned")
    Y = np.array([label_of[int(h)] for h in hadm], dtype=np.int8)  # (n, 50), codes order
    return [int(h) for h in hadm], X, Y


def predict(model, X, batch_size, device):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            logits = model(X[i:i + batch_size].float()).squeeze(-1)
            out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train_one_probe(Xtr, ytr_np, Xval, yval_np, input_dim, args, device):
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score

    model = build_probe(input_dim, args.hidden, args.arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    ytr = torch.from_numpy(ytr_np.astype(np.float32)).to(device)
    n = Xtr.shape[0]

    # Sample-level reweighting for MLPs: iterate positives, replay negatives freely
    pos_idx = torch.where(ytr == 1)[0]
    neg_idx = torch.where(ytr == 0)[0]
    use_alt = args.arch == "mlp" and len(pos_idx) >= 1 and len(neg_idx) >= 1
    
    best_f1, best_state, best_epoch = -1.0, None, -1
    stuck_counter = 0  # count epochs where train F1 stays 0 (check for stuck neurons)
    for epoch in range(args.epochs):
        model.train()
        if use_alt:
            # Shuffle positives, sample random negatives with replacement (one per positive)
            pos_shuffle = pos_idx[torch.randperm(len(pos_idx), device=device)]
            neg_sample = neg_idx[torch.randint(len(neg_idx), (len(pos_shuffle),), device=device)]
            perm = torch.empty(2 * len(pos_shuffle), dtype=torch.long, device=device)
            perm[0::2] = pos_shuffle
            perm[1::2] = neg_sample
            n_iter = perm.shape[0]
        else:
            perm = torch.randperm(n, device=device)
            n_iter = n
        for i in range(0, n_iter, args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            logits = model(Xtr[idx].float()).squeeze(-1)
            loss = criterion(logits, ytr[idx])
            loss.backward()
            opt.step()

        probs = predict(model, Xval, args.eval_batch_size, device)
        f1 = f1_score(yval_np, (probs >= args.threshold).astype(int), zero_division=0)
        # Track train F1 to detect stuck neurons/dead ReLUs
        probs_tr = predict(model, Xtr, args.eval_batch_size, device)
        f1_tr = f1_score(ytr_np, (probs_tr >= args.threshold).astype(int), zero_division=0)
        if f1_tr == 0.0:
            stuck_counter += 1
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)  # roll back to the best-val-F1 epoch
    return model, best_f1, best_epoch, stuck_counter


def run_seed(seed, code_list, K, hadm_tr, hadm_val, Xtr, Ytr, Xval, Yval,
             input_dim, hs_model_id, args, device, out_dir):
    """Train all K probes for one seed and write checkpoints/predictions/metrics into out_dir."""
    import torch
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    # Re-seed per run so probe init + minibatch shuffling differ across seeds (this is the
    # variation the robustness study is measuring)
    torch.manual_seed(seed)
    np.random.seed(seed)

    per_code = {}
    preds_val_mat = np.zeros((len(hadm_val), K), dtype=np.int8)
    val_frames, train_frames = [], []

    t0 = time.time()
    for j in range(K):
        code = code_list[j]
        model, best_f1, best_epoch, stuck_counter = train_one_probe(
            Xtr, Ytr[:, j], Xval, Yval[:, j], input_dim, args, device)

        ckpt = out_dir / f"probe_{sanitize(code)}.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "code": code,
            "code_index": j,
            "teacher_id": args.teacher_id,
            "arch": args.arch,
            "seed": seed,
            "num_layers": args.num_layers,
            "input_dim": input_dim,
            "hidden": args.hidden,
            "best_epoch": best_epoch,
            "best_val_f1": best_f1,
            "stuck_epochs": stuck_counter,
        }, ckpt)

        probs_val = predict(model, Xval, args.eval_batch_size, device)
        probs_train = predict(model, Xtr, args.eval_batch_size, device)
        preds_val = (probs_val >= args.threshold).astype(int)
        preds_val_mat[:, j] = preds_val

        yval, ytr = Yval[:, j], Ytr[:, j]
        auc = float(roc_auc_score(yval, probs_val)) if len(np.unique(yval)) > 1 else float("nan")
        per_code[code] = {
            "f1": float(f1_score(yval, preds_val, zero_division=0)),
            "precision": float(precision_score(yval, preds_val, zero_division=0)),
            "recall": float(recall_score(yval, preds_val, zero_division=0)),
            "auc": auc,
            "n_pos_val": int(yval.sum()),
            "n_pos_train": int(ytr.sum()),
            "best_epoch": best_epoch,
            "best_val_f1": float(best_f1),
        }

        val_frames.append(pd.DataFrame({"hadm_id": hadm_val, "code": code,
                                        "prob": probs_val, "label": yval}))
        train_frames.append(pd.DataFrame({"hadm_id": hadm_tr, "code": code,
                                          "prob": probs_train, "label": ytr}))

        print(f"  [{j+1:2d}/{K}] {code:6s}  val_f1={per_code[code]['f1']:.3f}  "
              f"auc={auc:.3f}  best_epoch={best_epoch}  "
              f"({(time.time()-t0)/(j+1):.1f}s/probe)", file=sys.stderr)

    pd.concat(val_frames, ignore_index=True).to_parquet(out_dir / "predictions_val.parquet", index=False)
    pd.concat(train_frames, ignore_index=True).to_parquet(out_dir / "predictions_train.parquet", index=False)

    # Aggregate val metrics over the trained codes
    Yval_K = Yval[:, :K]
    aucs = [v["auc"] for v in per_code.values() if np.isfinite(v["auc"])]
    metrics = {
        "teacher_id": args.teacher_id,
        "arch": args.arch,
        "seed": seed,
        "hidden_states_model_id": hs_model_id,
        "n_codes": K,
        "n_train": len(hadm_tr),
        "n_val": len(hadm_val),
        "config": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "hidden": args.hidden,
            "num_layers": args.num_layers, "input_dim": input_dim, "threshold": args.threshold,
        },
        "aggregate": {
            "micro_f1": float(f1_score(Yval_K, preds_val_mat, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(Yval_K, preds_val_mat, average="macro", zero_division=0)),
            "mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
            "median_auc": float(np.median(aucs)) if aucs else float("nan"),
        },
        "per_code": per_code,
    }
    (out_dir / "metrics_val.json").write_text(json.dumps(metrics, indent=2))

    agg = metrics["aggregate"]
    print("=" * 64)
    print(f"Seed {seed} done: {K} probes, teacher_id={args.teacher_id}")
    print(f"  micro_f1={agg['micro_f1']:.4f}  macro_f1={agg['macro_f1']:.4f}  "
          f"mean_auc={agg['mean_auc']:.4f}")
    print(f"  outputs -> {out_dir}")
    print(f"  total time: {time.time()-t0:.0f}s", file=sys.stderr)
    return metrics


def _meanstd(vals):
    # mean/std over seeds, ignoring NaNs (a code with no val positives has NaN AUC); std is the
    # sample std (ddof=1), 0.0 for a single value, NaN if nothing is finite
    a = np.array(vals, dtype=np.float64)
    finite = a[np.isfinite(a)]
    if len(finite) == 0:
        mean = std = float("nan")
    else:
        mean = float(np.mean(finite))
        std = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    return {"mean": mean, "std": std,
            "values": [None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)
                       for v in vals]}


def summarize_seeds(metrics_by_seed, codes_k, seeds, args, teacher_root):
    agg = {m: _meanstd([metrics_by_seed[s]["aggregate"][m] for s in seeds])
           for m in ("micro_f1", "macro_f1", "mean_auc", "median_auc")}
    per_code = {}
    for code in codes_k:
        per_code[code] = {metric: _meanstd([metrics_by_seed[s]["per_code"][code][metric] for s in seeds])
                          for metric in ("f1", "precision", "recall", "auc")}
    return {
        "teacher_id": args.teacher_id, "arch": args.arch,
        "seeds": seeds, "n_seeds": len(seeds), "n_codes": len(codes_k),
        "per_seed_dirs": {str(s): str(teacher_root / f"seed_{s}") for s in seeds},
        "aggregate_across_seeds": agg,
        "per_code": per_code,
    }


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


def run(args):
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    codes = json.load(open(args.codes))
    code_list = [c["icd_code"] for c in codes]
    K = len(code_list) if not args.max_codes else min(args.max_codes, len(code_list))

    cohort = pd.read_parquet(args.cohort)
    hs_dir = Path(args.hs_dir)

    # Load the hidden states ONCE and reuse across every seed -- reloading 14 GB per seed
    # would dominate runtime
    print(f"Loading hidden states (device={device}) ...", file=sys.stderr)
    hadm_tr, Xtr_np, Ytr = load_split(hs_dir / "train.h5", cohort, "train", codes, args.limit_train, args.num_layers)
    hadm_val, Xval_np, Yval = load_split(hs_dir / "val.h5", cohort, "val", codes, args.limit_val, args.num_layers)

    # Warn if train.h5 looks incomplete (extraction still running / interrupted)
    n_train_cohort = int((cohort["split"] == "train").sum())
    if not args.limit_train and len(hadm_tr) < n_train_cohort:
        print(f"WARNING: train.h5 has {len(hadm_tr)} rows but cohort train split has "
              f"{n_train_cohort} -- extraction may be incomplete", file=sys.stderr)

    input_dim = Xtr_np.shape[1]
    Xtr = torch.from_numpy(Xtr_np).to(device)   # fp16 resident, reused across all probes/seeds
    Xval = torch.from_numpy(Xval_np).to(device)
    del Xtr_np, Xval_np
    print(f"train X: {tuple(Xtr.shape)}  val X: {tuple(Xval.shape)}  "
          f"input_dim={input_dim}  codes={K}", file=sys.stderr)

    # Linear probes default to a separate root so they don't clobber the MLP probes
    out_root = args.out_dir or (SCRATCH_ROOT + "/probes_linear" if args.arch == "linear" else DEFAULT_OUT)
    teacher_root = Path(out_root) / args.teacher_id

    # Provenance: record which teacher actually produced these hidden states, if known
    hs_meta_path = hs_dir / "metadata.json"
    hs_model_id = None
    if hs_meta_path.exists():
        hs_model_id = json.loads(hs_meta_path.read_text()).get("model_id")

    # A single seed keeps writing to the flat <teacher_root>/ (backward-compatible: the whole
    # downstream pipeline reads there, and it doubles as the single-seed baseline). A multi-seed
    # run namespaces each seed into seed_<seed>/ so the robustness runs stay separate and never
    # clobber that baseline.
    seeds = [args.seed + i for i in range(max(1, args.num_seeds))]
    multi = len(seeds) > 1
    metrics_by_seed = {}
    for k, seed in enumerate(seeds):
        out_dir = teacher_root / f"seed_{seed}" if multi else teacher_root
        out_dir.mkdir(parents=True, exist_ok=True)
        if multi:
            print(f"\n########## seed {seed}  ({k+1}/{len(seeds)}) -> {out_dir} ##########",
                  file=sys.stderr)
        metrics_by_seed[seed] = run_seed(seed, code_list, K, hadm_tr, hadm_val, Xtr, Ytr,
                                         Xval, Yval, input_dim, hs_model_id, args, device, out_dir)

    if multi:
        summary = summarize_seeds(metrics_by_seed, code_list[:K], seeds, args, teacher_root)
        (teacher_root / "multi_seed_summary.json").write_text(json.dumps(_clean(summary), indent=2))
        a = summary["aggregate_across_seeds"]
        print("=" * 64)
        print(f"Multi-seed done: {len(seeds)} seeds {seeds}, teacher_id={args.teacher_id}")
        for m in ("micro_f1", "macro_f1", "mean_auc"):
            print(f"  {m}: {a[m]['mean']:.4f} ± {a[m]['std']:.4f}")
        print(f"  summary -> {teacher_root / 'multi_seed_summary.json'}")

    # Preserve the historical (metrics, out_dir) contract: return the first seed's
    first = seeds[0]
    return metrics_by_seed[first], (teacher_root / f"seed_{first}" if multi else teacher_root)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hs-dir", default=DEFAULT_HS_DIR, help="dir with train.h5 / val.h5")
    ap.add_argument("--cohort", default=str(REPO / "data" / "processed" / "cohort_split.parquet"))
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--out-dir", default="",
                    help=f"output root (default: {DEFAULT_OUT}, or .../probes_linear when --arch linear)")
    ap.add_argument("--arch", default="mlp", choices=["mlp", "linear"],
                    help="probe architecture: 2-layer MLP (default) or single linear layer")
    ap.add_argument("--num-layers-used", "--num-layers", dest="num_layers", type=int, default=16,
                    help="use the last N (deepest) teacher layers from the hidden-state file "
                         "(1, 2, 4, 8, or 16; default 16 = current behavior)")
    ap.add_argument("--teacher-id", default=DEFAULT_TEACHER,
                    help="namespaces output paths + metadata (e.g. deepseek-llama-70b later)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-codes", type=int, default=0, help="train only first N codes (debug; 0=all)")
    ap.add_argument("--limit-train", type=int, default=0, help="cap train admissions (debug; 0=all)")
    ap.add_argument("--limit-val", type=int, default=0, help="cap val admissions (debug; 0=all)")
    ap.add_argument("--device", default="", help="cuda / cpu (default: auto)")
    ap.add_argument("--seed", type=int, default=42, help="base seed (first seed when --num-seeds>1)")
    ap.add_argument("--num-seeds", type=int, default=1,
                    help="train this many seeds (seed, seed+1, ...); each goes to seed_<seed>/, "
                         "and >1 also writes a mean/std multi_seed_summary.json")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

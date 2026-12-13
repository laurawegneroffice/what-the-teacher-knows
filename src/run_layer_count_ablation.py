"""Layer-count ablation: how many of the last teacher layers do the probes (and, for MLP, the
student distilled from them) actually need?
"""

import argparse
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from paths import SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
PY = sys.executable
RESULTS = REPO / "results"
DEFAULT_HS_DIR = SCRATCH_ROOT + "/hidden_states"

# Per-arch defaults: (layer counts to TRAIN, layer counts that are summary-only baseline, train student?)
DEFAULTS = {
    "mlp":    {"layers": [8, 4], "baseline": [16], "student": True},
    "linear": {"layers": [16, 8, 4, 2, 1], "baseline": [], "student": False},
}


def probe_root(N, arch):
    if arch == "linear":
        return SCRATCH_ROOT + "/probes_linear" if N == 16 else f"${SCRATCH_ROOT}/probes_linear_layers_{N}"
    return SCRATCH_ROOT + "/probes" if N == 16 else f"${SCRATCH_ROOT}/probes_layers_{N}"


def student_root(N, arch):
    if arch == "linear":
        return SCRATCH_ROOT + "/student_linear" if N == 16 else f"${SCRATCH_ROOT}/student_linear_layers_{N}"
    return SCRATCH_ROOT + "/student" if N == 16 else f"${SCRATCH_ROOT}/student_layers_{N}"


def probe_dir(args, N):
    return Path(probe_root(N, args.arch)) / args.teacher_id


def student_dir(args, N):
    return Path(student_root(N, args.arch)) / args.teacher_id


def resolve(args):
    d = DEFAULTS[args.arch]
    layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else list(d["layers"])
    baseline = [int(x) for x in args.baseline_layers.split(",") if x.strip()] if args.baseline_layers \
        else list(d["baseline"])
    do_student = d["student"] and not args.probe_only
    all_layers = sorted(set(layers) | set(baseline), reverse=True)
    return layers, baseline, do_student, all_layers


def stages_for(args, N, do_student):
    pr, pdir = probe_root(N, args.arch), probe_dir(args, N)
    stages = [
        {"name": f"train_probes {args.arch} (K={N})", "markers": [pdir / "metrics_val.json"],
         "cmd": [PY, str(SRC / "train_probes.py"), "--hs-dir", args.hs_dir, "--out-dir", pr,
                 "--teacher-id", args.teacher_id, "--arch", args.arch, "--num-layers-used", str(N)]},
        {"name": f"tune probes (K={N})", "markers": [pdir / "tuned_thresholds.json"],
         "cmd": [PY, str(SRC / "tune_probe_thresholds.py"), "--probes-dir", pr,
                 "--teacher-id", args.teacher_id]},
    ]
    if do_student:
        sr, sdir = student_root(N, args.arch), student_dir(args, N)
        stages += [
            {"name": f"distill student (K={N})", "markers": [sdir / "metrics.json"],
             "cmd": [PY, str(SRC / "distill_to_modernbert.py"), "--probes-dir", pr, "--out-dir", sr,
                     "--teacher-id", args.teacher_id]},
            {"name": f"tune student (K={N})", "markers": [sdir / "tuned_thresholds.json"],
             "cmd": [PY, str(SRC / "tune_probe_thresholds.py"), "--out-dir", str(sdir),
                     "--predictions", str(sdir / "predictions_val.parquet")]},
        ]
    return stages


def run(args):
    layers, baseline, do_student, all_layers = resolve(args)
    print(f"Layer-count ablation | arch={args.arch} | teacher={args.teacher_id} | "
          f"training K={layers} | baseline (summary-only) K={baseline} | "
          f"student={'yes' if do_student else 'no (probe-only)'}\n")
    for N in layers:
        stages = stages_for(args, N, do_student)
        for i, st in enumerate(stages, 1):
            bar = "=" * 70
            if all(Path(m).exists() for m in st["markers"]):
                print(f"{bar}\n[SKIP] K={N} {i}/{len(stages)} {st['name']} (outputs exist)\n{bar}")
                continue
            print(f"{bar}\n[RUN ] K={N} {i}/{len(stages)} {st['name']}\n  {shlex.join(st['cmd'])}\n{bar}")
            if args.dry_run:
                continue
            rc = subprocess.run(st["cmd"]).returncode
            if rc != 0:
                sys.exit(f"Stopped: '{st['name']}' failed (exit {rc}).")

    if args.dry_run:
        print("(dry-run) commands printed; skipping summary")
        return
    build_summary(args, layers, baseline, do_student, all_layers)


def _read_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def probe_metrics(args, N):
    m = _read_json(probe_dir(args, N) / "metrics_val.json")
    tuned = _read_json(probe_dir(args, N) / "metrics_val_tuned.json")
    if m is None:
        return None
    agg = m.get("aggregate", {})
    out = {"mean_auc": agg.get("mean_auc"), "micro_f1_05": agg.get("micro_f1"),
           "macro_f1_05": agg.get("macro_f1"), "input_dim": m.get("config", {}).get("input_dim")}
    if tuned:
        out["micro_f1_tuned"] = tuned["aggregate"]["tuned"]["micro_f1"]
        out["macro_f1_tuned"] = tuned["aggregate"]["tuned"]["macro_f1"]
    return out


def student_metrics(args, N):
    m = _read_json(student_dir(args, N) / "metrics.json")
    if m is None:
        return None
    return {"val": m["val"]["aggregate"], "test": m["test"]["aggregate"], "best_epoch": m.get("best_epoch")}


def build_summary(args, layers, baseline, do_student, all_layers):
    rows = []
    for N in all_layers:
        rows.append({"num_layers": N, "is_baseline": N in baseline,
                     "probe": probe_metrics(args, N),
                     "student": student_metrics(args, N) if do_student else None,
                     "probe_dir": str(probe_dir(args, N)),
                     "student_dir": str(student_dir(args, N)) if do_student else None})
    # Best K by probe tuned micro-F1 (falls back to mean AUC) -- the crux of that prediction
    scored = [(r["num_layers"], (r["probe"] or {}).get("micro_f1_tuned") or (r["probe"] or {}).get("mean_auc"))
              for r in rows if r["probe"]]
    best_k = max(scored, key=lambda kv: (kv[1] if kv[1] is not None else -1))[0] if scored else None

    payload = {"teacher_id": args.teacher_id, "arch": args.arch, "probe_only": not do_student,
               "layer_counts": all_layers, "trained_here": layers, "baseline": baseline,
               "best_k_by_probe_f1": best_k, "rows": rows}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "layer_count_ablation.json").write_text(json.dumps(payload, indent=2))
    (RESULTS / "layer_count_ablation.md").write_text(build_md(payload))
    print("=" * 64)
    print(f"Layer-count ablation summary (arch={args.arch}):")
    for r in rows:
        pa = r["probe"].get("micro_f1_tuned") if r["probe"] else None
        star = "  <-- best" if r["num_layers"] == best_k else ""
        print(f"  K={r['num_layers']:2d}: probe micro-F1 (tuned)={fmt(pa)}{star}"
              + ("  (baseline)" if r["is_baseline"] else ""))
    print(f"Wrote {RESULTS / 'layer_count_ablation.json'}\n      {RESULTS / 'layer_count_ablation.md'}")


def fmt(v):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


def build_md(p):
    probe_only = p["probe_only"]
    L = [f"# Layer-count ablation — {p['teacher_id']} ({p['arch']} probes)\n",
         f"Probes trained on the last K (deepest) teacher layers, K ∈ {p['layer_counts']}. "
         + ("Linear probes, compared on **val** (probe-only, no student). "
            if probe_only else "Probe → student pipeline. ")
         + "input_dim = K × hidden. Probe F1 is the tuned-threshold value.\n"]
    if p["baseline"]:
        L.append(f"_K={p['baseline']} is the existing primary run (summary-only); "
                 f"K={p['trained_here']} trained here._\n")
    if p["best_k_by_probe_f1"] is not None:
        L.append(f"**Best K by probe tuned micro-F1: K = {p['best_k_by_probe_f1']}.** "
                 "(Hypothesis: a small K may beat K=16 by cutting input dimensionality.)\n")

    if probe_only:
        L.append("| K layers | input_dim | probe mean AUC | probe micro-F1 @0.5 | "
                 "probe micro-F1 (tuned) | probe macro-F1 (tuned) |")
        L.append("|---:|---:|---:|---:|---:|---:|")
        for r in p["rows"]:
            pr = r["probe"]
            star = " ★" if r["num_layers"] == p["best_k_by_probe_f1"] else ""
            if pr is None:
                L.append(f"| {r['num_layers']}{star} | " + " | ".join(["_pending_"] + ["—"] * 4) + " |")
                continue
            L.append(f"| {r['num_layers']}{star} | {pr.get('input_dim', '—')} | {fmt(pr['mean_auc'])} | "
                     f"{fmt(pr['micro_f1_05'])} | {fmt(pr.get('micro_f1_tuned'))} | "
                     f"{fmt(pr.get('macro_f1_tuned'))} |")
        L.append("\n_If a small K matches or beats K=16 on val, the deeper layers add no probe "
                 "signal and cheaper extraction (fewer layers stored) suffices._\n")
    else:
        L.append("| K layers | input_dim | probe mean AUC | probe micro-F1 (tuned) | "
                 "probe macro-F1 (tuned) | student test micro-F1 | student test macro-F1 |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|")
        for r in p["rows"]:
            pr, s = r["probe"], r["student"]
            tag = " (baseline)" if r["is_baseline"] else ""
            if pr is None and s is None:
                L.append(f"| {r['num_layers']}{tag} | " + " | ".join(["_pending_"] + ["—"] * 5) + " |")
                continue
            L.append(f"| {r['num_layers']}{tag} | {pr.get('input_dim', '—') if pr else '—'} | "
                     f"{fmt(pr['mean_auc']) if pr else '—'} | {fmt(pr.get('micro_f1_tuned')) if pr else '—'} | "
                     f"{fmt(pr.get('macro_f1_tuned')) if pr else '—'} | "
                     f"{fmt(s['test']['micro_f1']) if s else '—'} | {fmt(s['test']['macro_f1']) if s else '—'} |")
        L.append("\n_A K that matches 16-layer student test F1 with fewer layers means cheaper "
                 "extraction at no accuracy cost._\n")
    return "\n".join(L) + "\n"


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--arch", default="mlp", choices=["mlp", "linear"],
                    help="mlp: probe->student at K=8,4 (+16 baseline); linear: probe-only at K=16,8,4,2,1")
    ap.add_argument("--layers", default="", help="comma-sep K to train (default: per --arch)")
    ap.add_argument("--baseline-layers", default="", help="comma-sep K that are summary-only (default: per --arch)")
    ap.add_argument("--probe-only", action="store_true", help="skip student distillation (probes only)")
    ap.add_argument("--hs-dir", default=DEFAULT_HS_DIR, help="dir with train.h5 / val.h5 (all 16 layers)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without launching")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
    run(build_parser().parse_args())

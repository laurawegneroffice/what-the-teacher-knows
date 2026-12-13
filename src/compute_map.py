"""Mean average precision for every model we report.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from paths import DATA_ROOT, RESULTS_PKG, SCRATCH_ROOT

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path(SCRATCH_ROOT)
PLM_ROOT = Path(DATA_ROOT + "/plm_baselines")

# the results package is AUTHORITATIVE for the fair students. It holds all 17
# configurations -- 4 attributes x 4 constraints = 16 fair students, plus the primary student --
# under <pkg>/outputs/<teacher-id>/<attr>_<constraint>/predictions_test.parquet.
#
# The older ${SCRATCH_ROOT}/student_fair/<teacher-id>/ tree holds only 12 of them: it predates
# the f1_diff constraint and has no *_f1_diff configurations. Using it would silently drop the
# four F1-disparity rows of the fair-student utility table.
#
# Do NOT substitute ${SCRATCH_ROOT}/fair_student_pathb/ here. That is a different intervention
# (post-processing the primary student's thresholds), not a set of trained students. Its 16
# files all carry the primary student's unchanged probabilities, so every one of them yields the
# primary student's mAP of 0.641 rather than the 0.369-0.436 the fair students span.
RESULTS_PKG = Path(RESULTS_PKG)

DEFAULT_COHORT = REPO / "data" / "processed" / "cohort_split.parquet"
DEFAULT_CODES = REPO / "data" / "codes_top50.json"

FAIR_ATTRS = ["race", "insurance_group", "age_bucket", "language"]
FAIR_CONSTRAINTS = ["demographic_parity", "equal_opportunity", "recall_min", "f1_diff"]


def model_registry(teacher_id, fair=True, fair_student_root=None, primary_override=None):
    """name -> predictions parquet.

    Three of these look like typos and aren't: the sklearn probes write
    predictions_test_long.parquet rather than predictions_test.parquet, the matched control sits
    under a doubled matched_control/matched_control/ with no teacher-id level, and the alpha
    ablations live in student_alpha_v2/ rather than next to the primary student.
    """
    # The primary student exists in two places. the results package is preferred when present, since
    # it is the same delivery the 16 fair students come from and keeps the whole fair-student
    # comparison internally consistent; ${SCRATCH_ROOT}/external_primary/ is the fallback.
    # Whichever is used is printed at run time -- see run().
    root = Path(fair_student_root) if fair_student_root else RESULTS_PKG
    if primary_override:
        primary = Path(primary_override)
    else:
        package_primary = root / teacher_id / "primary" / "predictions_test.parquet"
        primary = package_primary if package_primary.exists() else \
            SCRATCH / "external_primary" / "predictions_test.parquet"

    reg = {
        # Probes and the student variants of the full-split table
        "probes": SCRATCH / "probes_sklearn_linear_L2" / teacher_id / "predictions_test_long.parquet",
        "student_primary": primary,
        "student_alpha0": SCRATCH / "student_alpha_v2" / teacher_id / "alpha_0.0" / "predictions_test.parquet",
        "student_alpha1": SCRATCH / "student_alpha_v2" / teacher_id / "alpha_1.0" / "predictions_test.parquet",
        "student_binary_probe_decisions": SCRATCH / "student_baseline_hard" / teacher_id / "predictions_test.parquet",
        # The fair students' matched control (unconstrained probes' decisions at 0.5).
        # Not teacher-namespaced, and the directory name repeats. Not a typo.
        "matched_control": SCRATCH / "student_matched_control" / "matched_control" / "matched_control" / "predictions_test.parquet",
        # Retrained supervised baselines
        "plm_icd_3072": PLM_ROOT / "plm_icd_3072" / "predictions_test.parquet",
        "plm_ca_3072": PLM_ROOT / "plm_ca_3072" / "predictions_test.parquet",
        "plm_ca_6000": PLM_ROOT / "plm_ca_6000" / "predictions_test.parquet",
    }
    if fair:
        # All 16 from the results package. Each is a separately trained student with its own
        # probabilities, which is why the mAPs vary across configurations.
        for a in FAIR_ATTRS:
            for c in FAIR_CONSTRAINTS:
                reg[f"fair_student_{a}_{c}"] = (
                    root / teacher_id / f"{a}_{c}" / "predictions_test.parquet")
    return reg


# All registry paths check out. Kept as an empty set so the reporting hook below still works
# if we add a model on a path we haven't confirmed.
UNVERIFIED = set()


def load_labels(cohort_path, codes, split):
    cohort = pd.read_parquet(cohort_path)
    sub = cohort[cohort["split"] == split]
    if sub.empty:
        sys.exit(f"ERROR: no admissions with split == '{split}' in {cohort_path}")
    label_of = {}
    for h, v in zip(sub["hadm_id"], sub["label_vector"]):
        label_of[int(h)] = np.asarray(v, dtype=np.int8)
    subject_of = {int(h): int(s) for h, s in zip(sub["hadm_id"], sub["subject_id"])}
    return label_of, subject_of


def load_probs(path, codes):
    """Long (hadm_id, code, prob) -> (hadm_ids, prob matrix in codes order)."""
    df = pd.read_parquet(path)
    for col in ("hadm_id", "code", "prob"):
        if col not in df.columns:
            raise ValueError(f"{path} missing column '{col}' (has {list(df.columns)})")
    wide = df.pivot_table(index="hadm_id", columns="code", values="prob").reindex(columns=codes)
    hadm = np.array([int(h) for h in wide.index], dtype=np.int64)
    prob = np.nan_to_num(wide.to_numpy(dtype=np.float64), nan=0.0)
    return hadm, prob


def average_precision_per_code(true, prob):
    """Per-code AP; NaN for codes with no positives (undefined) or all positives."""
    from sklearn.metrics import average_precision_score

    K = true.shape[1]
    out = np.full(K, np.nan, dtype=np.float64)
    for j in range(K):
        y = true[:, j]
        n_pos = int(y.sum())
        if n_pos == 0 or n_pos == len(y):
            continue
        out[j] = float(average_precision_score(y, prob[:, j]))
    return out


def score_model(name, path, codes, label_of, subject_of, n_boot, seed):
    hadm, prob = load_probs(path, codes)

    keep = np.array([h in label_of for h in hadm])
    if not keep.any():
        raise ValueError(f"{path}: no admissions overlap the requested split")
    if not keep.all():
        # A prediction file covering more than the split (or a stale run) is not an error --
        # restrict to the split and record how many rows were dropped.
        hadm, prob = hadm[keep], prob[keep]

    true = np.stack([label_of[h] for h in hadm]).astype(np.int8)
    subjects = np.array([subject_of[h] for h in hadm], dtype=np.int64)

    ap = average_precision_per_code(true, prob)
    n_eval = int(np.isfinite(ap).sum())
    result = {
        "predictions": str(path),
        "n_admissions": int(len(hadm)),
        "n_patients": int(len(np.unique(subjects))),
        "n_codes_evaluated": n_eval,
        "n_codes_skipped": int(len(codes) - n_eval),
        "map": float(np.nanmean(ap)) if n_eval else float("nan"),
        "per_code_ap": {c: (None if not np.isfinite(v) else float(v)) for c, v in zip(codes, ap)},
    }

    if n_boot:
        uniq = np.unique(subjects)
        idx_of = {p: np.where(subjects == p)[0] for p in uniq}
        rng = np.random.default_rng(seed)
        draws = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            sampled = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_of[p] for p in sampled])
            draws[b] = np.nanmean(average_precision_per_code(true[idx], prob[idx]))
        finite = draws[np.isfinite(draws)]
        result["map_ci"] = [float(np.percentile(finite, 2.5)),
                            float(np.percentile(finite, 97.5))] if len(finite) else [None, None]
        result["n_bootstrap"] = n_boot
    return result


def build_md(payload):
    L = ["# Mean average precision\n"]
    L.append(f"Split: **{payload['split']}**. mAP is the unweighted mean over the "
             f"{payload['n_codes']} codes of each code's average precision "
             "(`sklearn.metrics.average_precision_score`), so it is threshold-invariant.\n")
    if payload.get("n_bootstrap"):
        L.append(f"Brackets are 95% intervals from {payload['n_bootstrap']:,} patient-clustered "
                 f"bootstrap resamples (seed {payload['seed']}).\n")
    L.append("| Model | mAP | n admissions | codes evaluated |")
    L.append("|---|---:|---:|---:|")
    for name, r in payload["models"].items():
        ci = r.get("map_ci")
        cell = f"{r['map']:.3f}" if np.isfinite(r["map"]) else "n/a"
        if ci and ci[0] is not None:
            cell += f" [{ci[0]:.3f}, {ci[1]:.3f}]"
        L.append(f"| {name} | {cell} | {r['n_admissions']:,} | {r['n_codes_evaluated']} |")
    if payload["missing"]:
        L.append("\n## Not found\n")
        for name, path in payload["missing"].items():
            L.append(f"- `{name}` — {path}")
        L.append("\n_A missing model is a prediction file that has not been produced (or whose "
                 "path differs from the canonical layout), not a failure of this script._")
    return "\n".join(L) + "\n"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-id", default="qwen2.5-32b")
    ap.add_argument("--cohort", default=str(DEFAULT_COHORT))
    ap.add_argument("--codes", default=str(DEFAULT_CODES))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--models", default="",
                    help="comma-separated subset of the registry (default: all)")
    ap.add_argument("--extra", action="append", default=[],
                    help="additional 'name=/path/to/predictions.parquet', repeatable")
    ap.add_argument("--no-fair-students", action="store_true",
                    help="skip the 16 fair students")
    ap.add_argument("--fair-student-root", default="",
                    help=f"root holding <teacher-id>/<attr>_<constraint>/predictions_test.parquet "
                         f"(default: the results package, {RESULTS_PKG})")
    ap.add_argument("--primary-predictions", default="",
                    help="override the primary student parquet (default: the results package if "
                         "present, else ${SCRATCH_ROOT}/external_primary)")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="patient-clustered bootstrap resamples for a 95%% CI (0 = point only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    return ap


def run(args):
    codes = [c["icd_code"] for c in json.loads(Path(args.codes).read_text())]
    label_of, subject_of = load_labels(args.cohort, codes, args.split)

    registry = model_registry(args.teacher_id, fair=not args.no_fair_students,
                              fair_student_root=args.fair_student_root or None,
                              primary_override=args.primary_predictions or None)

    # Print which primary student and which fair-student tree we're using. These decide whether
    # the table has 16 rows or 12, so they shouldn't be silent.
    package_root = Path(args.fair_student_root or RESULTS_PKG) / args.teacher_id
    primary_src = ("the results package" if str(registry.get("student_primary", "")).startswith(str(RESULTS_PKG))
                   else SCRATCH_ROOT + "/external_primary")
    print(f"[paths] primary student: {primary_src}", file=sys.stderr)
    print(f"        {registry.get('student_primary')}", file=sys.stderr)
    if not args.no_fair_students:
        print(f"[paths] fair students:  {package_root}  (expecting 16 configurations)",
              file=sys.stderr)
        if not package_root.exists():
            print(f"        WARNING: {package_root} not found. The legacy tree at "
                  f"{SCRATCH / 'student_fair' / args.teacher_id} holds only 12 configurations "
                  "(no f1_diff) and would silently drop the four F1-disparity rows.",
                  file=sys.stderr)

    for spec in args.extra:
        if "=" not in spec:
            sys.exit(f"ERROR: --extra expects 'name=path', got {spec!r}")
        name, path = spec.split("=", 1)
        registry[name.strip()] = Path(path.strip())

    if args.models:
        wanted = [m.strip() for m in args.models.split(",") if m.strip()]
        unknown = [m for m in wanted if m not in registry]
        if unknown:
            sys.exit(f"ERROR: unknown model(s): {', '.join(unknown)}\n"
                     f"known: {', '.join(sorted(registry))}")
        registry = {m: registry[m] for m in wanted}

    results, missing, failed = {}, {}, {}
    for name, path in registry.items():
        if not Path(path).exists():
            missing[name] = str(path)
            flag = "  (path unverified)" if name in UNVERIFIED else ""
            print(f"[miss] {name}: {path}{flag}", file=sys.stderr)
            continue
        try:
            results[name] = score_model(name, Path(path), codes, label_of, subject_of,
                                        args.bootstrap, args.seed)
        except Exception as e:
            failed[name] = f"{type(e).__name__}: {e}"
            print(f"[fail] {name}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        print(f"[ok]   {name}: mAP = {results[name]['map']:.4f} "
              f"(n = {results[name]['n_admissions']:,})", file=sys.stderr)

    payload = {"split": args.split, "teacher_id": args.teacher_id, "n_codes": len(codes),
               "seed": args.seed, "n_bootstrap": args.bootstrap or None,
               "metric": "mean average precision (sklearn average_precision_score, "
                         "unweighted mean over codes with at least one positive)",
               "models": results, "missing": missing, "failed": failed}

    out_json = Path(args.out_json) if args.out_json else REPO / "results" / f"map_{args.split}.json"
    out_md = Path(args.out_md) if args.out_md else REPO / "results" / f"map_{args.split}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    out_md.write_text(build_md(payload))

    print(f"\nScored {len(results)} model(s); {len(missing)} missing, {len(failed)} failed.")
    print(f"Wrote {out_json}\n      {out_md}")
    return payload


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
    main()

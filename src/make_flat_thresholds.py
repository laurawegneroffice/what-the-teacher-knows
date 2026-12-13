"""Write the fixed-0.5 threshold file the tuning comparisons need.

The four paired_bootstrap_*_tuning scripts compare per-code tuned thresholds against a flat
0.5, and read that flat set from results/flat_0.5_thresholds.json. Nothing else writes it, so a
fresh clone falls over without this.

Output is a flat {code: threshold} map, same shape as tuned_thresholds.json, so the two are
interchangeable anywhere a threshold set is expected. Codes come from data/codes_top50.json so
the map always covers exactly the label space we're using.

  python src/make_flat_thresholds.py                 # 0.5 everywhere
  python src/make_flat_thresholds.py --value 0.3
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=str(REPO / "data" / "codes_top50.json"))
    ap.add_argument("--value", type=float, default=0.5,
                    help="the fixed threshold to assign to every code (default: 0.5)")
    ap.add_argument("--out", default="",
                    help="default: results/flat_<value>_thresholds.json")
    return ap


def run(args):
    codes_path = Path(args.codes)
    if not codes_path.exists():
        sys.exit(f"ERROR: code list not found at {codes_path}")

    codes = [c["icd_code"] for c in json.loads(codes_path.read_text())]
    if not codes:
        sys.exit(f"ERROR: {codes_path} contains no codes")
    if len(set(codes)) != len(codes):
        sys.exit(f"ERROR: {codes_path} contains duplicate codes")

    if not 0.0 <= args.value <= 1.0:
        sys.exit(f"ERROR: --value must be a probability in [0, 1], got {args.value}")

    thresholds = {code: float(args.value) for code in codes}

    # Default name carries the value so a non-0.5 run can't silently overwrite the 0.5 file
    # the bootstrap scripts hardcode.
    out_path = Path(args.out) if args.out else (
        REPO / "results" / f"flat_{args.value:g}_thresholds.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(thresholds, indent=2) + "\n")

    print(f"Wrote {len(thresholds)} codes at a fixed threshold of {args.value:g} to {out_path}")
    return thresholds, out_path


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()

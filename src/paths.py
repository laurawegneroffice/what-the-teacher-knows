"""Filesystem roots, read from environment variables.

Every absolute path in this project hangs off one of five roots, so nothing site-specific is
baked into the code:

    DATA_ROOT      long-term storage -- raw MIMIC, the PLM baselines, the results package
    SCRATCH_ROOT   scratch -- hidden states, probes, students, fairness outputs
    HOME_ROOT      cluster home
    USER_HOME      laptop home, where a local MIMIC copy might live
    RESULTS_PKG    the results package holding the 16 fair students + the primary student

Set them first, or copy scripts/paths.local.sh.example to scripts/paths.local.sh and source it
(that copy is gitignored). If something isn't set we fall back to a placeholder and warn on
stderr -- the placeholder doesn't exist anywhere, so you get a clear "no such file" rather than
quietly reading the wrong tree.

    from paths import DATA_ROOT, SCRATCH_ROOT

Running `python src/paths.py` prints whatever everything resolved to.
"""

import os
import sys

# Placeholders -- not real locations anywhere, see the docstring.
_FALLBACK = {
    "DATA_ROOT": "/data/icd-fairness",
    "SCRATCH_ROOT": "/scratch/icd-fairness",
    "HOME_ROOT": os.path.expanduser("~"),
    "USER_HOME": os.path.expanduser("~"),
}

_warned = False


def _resolve(name):
    global _warned
    value = os.environ.get(name)
    if value:
        return value.rstrip("/")
    if not _warned:
        _warned = True
        missing = [k for k in _FALLBACK if not os.environ.get(k)]
        print(
            f"[paths] WARNING: {', '.join(missing)} not set; using placeholder defaults.\n"
            f"[paths] Set them first, e.g.:  export DATA_ROOT=/data/myaccount "
            f"SCRATCH_ROOT=/scratch/myaccount\n"
            f"[paths] or: source scripts/paths.local.sh   (see README.md)",
            file=sys.stderr,
        )
    return _FALLBACK[name]


DATA_ROOT = _resolve("DATA_ROOT")
SCRATCH_ROOT = _resolve("SCRATCH_ROOT")
HOME_ROOT = _resolve("HOME_ROOT")
USER_HOME = _resolve("USER_HOME")

# Defaults under DATA_ROOT, so setting DATA_ROOT alone is usually enough.
_FALLBACK["RESULTS_PKG"] = f"{DATA_ROOT}/results-package/outputs"
RESULTS_PKG = _resolve("RESULTS_PKG")


def describe():
    """Human-readable summary of what the roots resolved to, for logging."""
    return "  ".join(f"{k}={v}" for k, v in (
        ("DATA_ROOT", DATA_ROOT), ("SCRATCH_ROOT", SCRATCH_ROOT),
        ("HOME_ROOT", HOME_ROOT), ("USER_HOME", USER_HOME),
        ("RESULTS_PKG", RESULTS_PKG)))


if __name__ == "__main__":
    print(describe())

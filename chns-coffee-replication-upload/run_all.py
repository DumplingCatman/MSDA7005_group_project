"""One-command reproduction of the CHNS coffee analysis.

Usage:
    python run_all.py            # run every analysis on the bundled cleaned data
    python run_all.py --clean    # also attempt data cleaning from data/raw (needs raw CHNS files)

Steps
-----
1. Descriptive analysis  -> outputs/tables/T01-T05, outputs/figures/F01-F07
2. RQ1 logistic models   -> outputs/tables/T06_RQ1_logit_models.csv
3. RQ2 heterogeneity     -> outputs/tables/T07-T09, outputs/rq2_summary.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true",
                        help="run the raw-data cleaning step before the analysis")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))

    if args.clean:
        from src import clean_chns
        print("[1/4] Cleaning raw CHNS files (data/raw) ...")
        code = clean_chns.main()
        if code != 0:
            print("Cleaning failed. See the message above; analysis stops.")
            return code

    import runpy

    from src import rq1_models, rq2_heterogeneity

    steps = [
        ("RQ1 logistic models (M1-M3)", rq1_models.run),
        ("RQ2 heterogeneity by age", rq2_heterogeneity.run),
    ]
    t0 = time.time()
    print("\n[1/3] Descriptive analysis (tables T01-T05, figures F01-F07)")
    runpy.run_module("src.descriptive", run_name="__main__")
    print(f"      done in {time.time() - t0:.1f}s")
    for i, (label, func) in enumerate(steps, start=2):
        t0 = time.time()
        print(f"\n[{i}/3] {label}")
        func()
        print(f"      done in {time.time() - t0:.1f}s")

    print("\nAll done. Results are in ./outputs")
    print("  tables/  T01-T09 (+T06b) CSV files")
    print("  figures/ F01-F07 (descriptive) and RQ1/RQ2 model figures")
    print("  rq1_summary.txt, rq2_summary.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

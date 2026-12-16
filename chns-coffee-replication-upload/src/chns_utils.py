"""Shared helpers for the CHNS coffee replication package."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "chns_coffee_clean.csv"
OUTPUT_DIR = ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

WAVES = [1993, 1997, 2000, 2004, 2006, 2009, 2011]
AGE3 = ["18-34", "35-54", "55+"]
PERIODS = ["1993-2000", "2004-2009", "2011"]

EDU_LABELS = {1: "Primary or below", 2: "Junior high", 3: "Senior high", 4: "College or above"}
OCC_LABELS = {
    1: "White-collar / manager",
    2: "Service",
    3: "Manual worker",
    4: "Agriculture / fishery",
    5: "Other / not working",
}


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_analysis_data() -> pd.DataFrame:
    """Load the analysis-ready person-wave file with explicit dtypes.

    The nullable integer columns written by the cleaning script are cast to
    plain int64 so that statsmodels / patsy formulas can consume them.
    """
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Analysis data not found at {DATA_FILE}. "
            "Put chns_coffee_clean.csv in data/ (see data/README.md)."
        )
    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    casts = {
        "coffee_use": "int64",
        "WAVE": "int64",
        "COMMID": "int64",
        "T1": "int64",
        "urban": "int64",
        "edu": "int64",
        "occup": "int64",
        "female": "int64",
        "income_q": "int64",
        "HHINCimp": "int64",
        "working": "int64",
    }
    for col, dtype in casts.items():
        df[col] = pd.to_numeric(df[col], errors="raise").astype(dtype)
    df["age"] = pd.to_numeric(df["age"], errors="raise").astype(float)
    df["log_income"] = pd.to_numeric(df["log_income"], errors="raise").astype(float)
    df["age_group"] = df["age_group"].astype(str)
    return df


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add the coding variables used by the RQ1 and RQ2 models."""
    out = df.copy()
    out["age3"] = out["age_group"].astype(str)
    out["period"] = pd.Series(
        pd.NA, index=out.index, dtype="string"
    ).mask(out["WAVE"] <= 2000, "1993-2000").mask(
        (out["WAVE"] > 2000) & (out["WAVE"] <= 2009), "2004-2009"
    ).mask(out["WAVE"] > 2009, "2011")
    # Five occupational categories: white-collar, service, manual, agriculture,
    # other/not working (retired, housework, other non-working, other jobs).
    # Coding follows the RQ2 member's script: 1-4 keep their labels, 5-8 are
    # collapsed into a single "other / not working" category.
    out["occ5"] = out["occup"].where(out["occup"] <= 4, 5)
    out["occupation"] = out["occ5"]
    out["occ5_label"] = out["occ5"].map(OCC_LABELS)
    out["edu_label_en"] = out["edu"].map(EDU_LABELS)
    sd = out["log_income"].std(ddof=1)
    out["income_z"] = (out["log_income"] - out["log_income"].mean()) / sd
    out["log_income_z"] = out["income_z"]
    # Group-mean-centred age within each age group (used in the RQ2 models).
    out["age_within"] = out["age"] - out.groupby("age_group")["age"].transform("mean")
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion, in percentage points."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)

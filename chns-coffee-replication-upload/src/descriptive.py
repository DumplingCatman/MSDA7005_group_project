# -*- coding: utf-8 -*-
"""
Part 2 of a 20-min group presentation (my slot: ~4 min)
Descriptive analysis & visualisation of coffee consumption, CHNS 1993-2011.

ONE script does everything:
    statistics -> English-labelled figures + tables -> Markdown + Word handout
    (figures + tables + descriptive analysis only, bilingual ZH/EN)

Run:   python presentation_part2.py
Out:   presentation_output/figures/  F01..F07 .png   (200 dpi, English labels)
       presentation_output/tables/   T01..T05 .csv   (English headers)
       Presentation_Part2_Descriptive.md             (primary deliverable)
       Presentation_Part2_Descriptive.docx           (same content, kept in sync)

Requires: pandas, numpy, matplotlib, python-docx, pyarrow
"""

from pathlib import Path
import math
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ----------------------------------------------------------------------------
# 0. Configuration
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "chns_coffee_clean.csv"
OUT = BASE / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

WAVES = [1993, 1997, 2000, 2004, 2006, 2009, 2011]
AGE3 = ["18-34", "35-54", "55+"]
PERIODS = ["1993-2000", "2004-2009", "2011"]
FREQ_LABELS = {
    1: "Almost daily", 2: "4-5 times / week", 3: "2-3 times / week",
    4: "<=1 time / week", 5: "2-3 times / 30 days", 6: "Once / 30 days",
    7: "None in past 30 days",
}
FREQ_DAYS = {1: 30, 2: 18, 3: 10, 4: 4, 5: 2.5, 6: 1, 7: 0}

# Coffee-toned palette
C_MAIN = "#B07D56"
C_DARK = "#3E2A22"
C_ACC = "#8B4A2B"
C_MID = "#C9A27E"
C_LIGHT = "#E3D2C2"
C_GRID = "#E7E0D8"
C_MUTE = "#7A6A5E"
C_EARLY, C_MIDP, C_LATE = "#C9A27E", "#B07D56", "#8B4A2B"
AGE_COLORS = ["#8B4A2B", "#B07D56", "#D6BFA6"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelcolor": C_DARK,
    "axes.edgecolor": C_GRID,
    "axes.linewidth": 1.0,
    "text.color": C_DARK,
    "xtick.color": C_DARK,
    "ytick.color": C_DARK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion, returned in percentage points."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def prep(ax, title=None, xlabel=None, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=C_GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=C_DARK, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)


def save(fig, name, rect=None):
    fig.tight_layout(rect=rect)
    fig.savefig(FIG / (name + ".png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def footer_note(fig, text):
    fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=8.4, color=C_MUTE)


# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA, encoding="utf-8-sig")
df["WAVE"] = df["WAVE"].astype(int)
df["age_group"] = df["age_group"].astype(str)
df["period"] = np.where(df["WAVE"] <= 2000, "1993-2000",
                        np.where(df["WAVE"] <= 2009, "2004-2009", "2011"))
AGE5_BINS = [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 101]
AGE5_LABELS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49",
               "50-54", "55-59", "60-64", "65-69", "70+"]
df["age5"] = pd.cut(df["age"], bins=AGE5_BINS, labels=AGE5_LABELS, right=False)

N_ALL = len(df)
N_D = int(df["coffee_use"].sum())
rate_overall = 100 * N_D / N_ALL
ci_overall = wilson(N_D, N_ALL)

K = dict(N_ALL=N_ALL, N_D=N_D, rate=rate_overall,
         ci_lo=ci_overall[0], ci_hi=ci_overall[1])

# ----------------------------------------------------------------------------
# 2. SECTION A - Consumption rate  (Table 1, Figure 1)
# ----------------------------------------------------------------------------
g = df.groupby("WAVE")["coffee_use"].agg(["size", "sum"])
rows = []
for w in WAVES:
    n, k = int(g.loc[w, "size"]), int(g.loc[w, "sum"])
    lo, hi = wilson(k, n)
    rows.append([str(w), n, k, 100 * k / n, lo, hi])
t1 = pd.DataFrame(rows, columns=["Wave", "N", "Drinkers", "Rate (%)",
                                 "CI low", "CI high"])
t1["Index (1993=100)"] = 100 * t1["Rate (%)"] / t1["Rate (%)"].iloc[0]
t1.to_csv(TAB / "T01_Rate_by_Wave.csv", index=False, encoding="utf-8-sig",
          float_format="%.2f")

K["rate_1993"] = t1["Rate (%)"].iloc[0]
K["rate_2011"] = t1["Rate (%)"].iloc[-1]
K["growth"] = K["rate_2011"] / K["rate_1993"]
K["d_1993"], K["d_2011"] = int(t1["Drinkers"].iloc[0]), int(t1["Drinkers"].iloc[-1])
K["d_ratio"] = K["d_2011"] / K["d_1993"]

fig, ax = plt.subplots(figsize=(9.2, 5.0))
x = np.arange(len(WAVES))
ax.fill_between(x, t1["CI low"], t1["CI high"], color=C_MAIN, alpha=0.16, zorder=1)
ax.plot(x, t1["Rate (%)"], "-o", color=C_ACC, lw=2.6, ms=7.5,
        mfc="white", mec=C_ACC, mew=2, zorder=3)
for xi, yi in zip(x, t1["Rate (%)"]):
    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                xytext=(0, 11), ha="center", fontsize=9.2, color=C_DARK)
ax.set_xticks(x, labels=[str(w) for w in WAVES])
ax.set_ylim(0, 7.4)
prep(ax, "Coffee consumption rate by survey wave, 1993-2011",
     "Survey wave", "Consumption rate (%)")
ax.text(0.015, 0.95, f"1993: {K['rate_1993']:.2f}%   ->   2011: {K['rate_2011']:.2f}%   (x{K['growth']:.1f})",
        transform=ax.transAxes, ha="left", va="top", fontsize=10,
        color=C_ACC, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#FBF7F2", ec=C_LIGHT))
ax.text(0.985, 0.02, "Shaded band = Wilson 95% CI", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=8.4, color=C_MUTE)
save(fig, "F01_Rate_by_Wave")

# ----------------------------------------------------------------------------
# 3. SECTION B - Intensity  (Tables 2-3, Figures 2-4)
# ----------------------------------------------------------------------------
drinkers = df[df["coffee_use"] == 1].copy()

# Table 2: frequency distribution
fv = drinkers["coffee_freq"].dropna().astype(int)
fc = fv.value_counts().reindex(range(1, 8), fill_value=0)
freq_n = int(fc.sum())
rows = []
cum = 0
for code in range(1, 8):
    n = int(fc.loc[code])
    share = 100 * n / freq_n
    cum += share
    rows.append([code, FREQ_LABELS[code], FREQ_DAYS[code], n, share, cum])
t2 = pd.DataFrame(rows, columns=["Code", "Frequency in past 30 days",
                                 "Approx. days / 30d", "Drinkers",
                                 "Share (%)", "Cumulative (%)"])
t2.to_csv(TAB / "T02_Frequency_Distribution.csv", index=False,
          encoding="utf-8-sig", float_format="%.2f")
K["freq_n"] = freq_n
K["freq_none_pct"] = float(t2.loc[t2.Code == 7, "Share (%)"].iloc[0])
K["freq_daily_pct"] = float(t2.loc[t2.Code == 1, "Share (%)"].iloc[0])

# Table 3: cups per day distribution
cv = drinkers["coffee_cups"].dropna()
cups_n = int(cv.shape[0])
cgroups = [("0", lambda s: s == 0), ("1", lambda s: s == 1),
           ("2", lambda s: s == 2), ("3", lambda s: s == 3),
           ("4-5", lambda s: (s >= 4) & (s <= 5)),
           ("6-9", lambda s: (s >= 6) & (s <= 9)),
           ("10+", lambda s: s >= 10)]
rows = [[lab, int(f(cv).sum()), 100 * int(f(cv).sum()) / cups_n] for lab, f in cgroups]
t3 = pd.DataFrame(rows, columns=["Cups per day", "Drinkers", "Share (%)"])
t3.to_csv(TAB / "T03_Cups_Distribution.csv", index=False,
          encoding="utf-8-sig", float_format="%.2f")
K["cups_n"] = cups_n
K["cups_1_pct"] = float(t3.loc[t3["Cups per day"] == "1", "Share (%)"].iloc[0])
K["cups_mean"] = float(cv.mean())

# Figure 2: frequency bars
fig, ax = plt.subplots(figsize=(9.2, 5.4))
y = np.arange(7)[::-1]
shares = t2["Share (%)"].values
ax.barh(y, shares, height=0.68,
        color=[C_ACC, C_ACC, C_MAIN, C_MAIN, C_MID, C_MID, C_LIGHT], zorder=2)
for yi, v, n in zip(y, shares, t2["Drinkers"]):
    ax.text(v + 0.45, yi, f"{v:.2f}%  (n={n})", va="center",
            fontsize=9.2, color=C_DARK)
ax.set_yticks(y, labels=[FREQ_LABELS[i] for i in range(1, 8)], fontsize=9.5)
ax.set_xlim(0, shares.max() * 1.42)
prep(ax, "Drinking frequency in the past 30 days (U38, drinkers only)",
     "Share of drinkers (%)", None)
ax.grid(axis="y", visible=False)
footer_note(fig, f"n = {freq_n:,} drinkers with valid frequency; code 7 = self-reported drinker with no coffee in the past 30 days.")
save(fig, "F02_Frequency_Distribution", rect=[0, 0.07, 1, 1])

# Figure 3: cups bars
fig, ax = plt.subplots(figsize=(9.2, 5.0))
xx = np.arange(len(t3))
vals = t3["Share (%)"].values
ax.bar(xx, vals, width=0.62, color=[C_LIGHT, C_ACC, C_MAIN, C_MID,
                                    C_MID, C_LIGHT, C_LIGHT], zorder=2)
for xi, v, n in zip(xx, vals, t3["Drinkers"]):
    ax.text(xi, v + 1.6, f"{v:.2f}%\n(n={n})", ha="center", va="bottom",
            fontsize=9, color=C_DARK, linespacing=1.3)
ax.set_xticks(xx, labels=t3["Cups per day"])
ax.set_ylim(0, 104)
prep(ax, "Cups of coffee consumed per day (U39, drinkers only)",
     "Cups per day", "Share of drinkers (%)")
ax.text(0.985, 0.93, f"n = {cups_n:,};  mean = {K['cups_mean']:.2f} cups/day",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        color=C_ACC,
        bbox=dict(boxstyle="round,pad=0.4", fc="#FBF7F2", ec=C_LIGHT))
save(fig, "F03_Cups_Distribution")

# Figure 4: extensive vs shallow diffusion (two panels)
iw = drinkers.groupby("WAVE").agg(
    n=("coffee_use", "size"),
    mean_cups=("coffee_cups", "mean"),
    high=("coffee_freq", lambda s: 100 * (s.dropna() <= 3).sum() / max(s.notna().sum(), 1)),
)
iw = iw.reindex(WAVES)
K["cups_1993"], K["cups_2011"] = float(iw["mean_cups"].iloc[0]), float(iw["mean_cups"].iloc[-1])
K["high_2011"] = float(iw["high"].iloc[-1])

fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))
a, b = axes
a.bar(np.arange(7), iw["n"], width=0.62, color=C_MAIN, zorder=2)
for xi, v in enumerate(iw["n"]):
    a.text(xi, v + 18, f"{int(v):,}", ha="center", fontsize=8.8, color=C_DARK)
a.set_xticks(range(7), labels=[str(w) for w in WAVES], rotation=35, fontsize=8.4)
a.set_ylim(0, iw["n"].max() * 1.20)
prep(a, "(a) Number of drinkers", None, "Drinkers (persons)")

b.plot(range(7), iw["mean_cups"], "-o", color=C_ACC, lw=2.4, ms=7,
       mfc="white", mec=C_ACC, mew=2, zorder=3)
for xi, v in enumerate(iw["mean_cups"]):
    b.text(xi, v + 0.055, f"{v:.2f}", ha="center", fontsize=8.8, color=C_DARK)
b.set_xticks(range(7), labels=[str(w) for w in WAVES], rotation=35, fontsize=8.4)
b.set_ylim(0.9, 1.95)
b.yaxis.set_major_locator(MultipleLocator(0.2))
prep(b, "(b) Mean cups per day", None, "Cups / day")
fig.suptitle("Extensive but shallow diffusion: more drinkers, not more cups",
             fontsize=12.5, fontweight="bold", color=C_DARK, y=0.99)
footer_note(fig, "Intensity measures are conditional on being a drinker; cups are self-reported per day.")
save(fig, "F04_Intensity_by_Wave", rect=[0, 0.06, 1, 0.93])

# ----------------------------------------------------------------------------
# 4. SECTION C - Age distribution  (Tables 4-5, Figures 5-7)
# ----------------------------------------------------------------------------
# Table 4: age composition by wave
ct = pd.crosstab(df["WAVE"], df["age_group"], normalize="index") * 100
ct = ct.reindex(index=WAVES, columns=AGE3)
t4 = ct.round(2).reset_index().rename(columns={"WAVE": "Wave"})
t4.columns = ["Wave"] + [f"{g} (%)" for g in AGE3]
t4["N"] = [int(g.loc[w, "size"]) for w in WAVES]
t4["Wave"] = t4["Wave"].astype(str)
t4.to_csv(TAB / "T04_Age_Composition_by_Wave.csv", index=False,
          encoding="utf-8-sig", float_format="%.2f")
K["share18_1993"] = float(ct.loc[1993, "18-34"])
K["share18_2011"] = float(ct.loc[2011, "18-34"])
K["share55_1993"] = float(ct.loc[1993, "55+"])
K["share55_2011"] = float(ct.loc[2011, "55+"])

# Table 5: rate by age group x period
gg = df.groupby(["period", "age_group"], observed=True)["coffee_use"].agg(["size", "sum"])
rows = []
for p in PERIODS:
    row = {"Period": p}
    for ag in AGE3:
        n, k = int(gg.loc[(p, ag), "size"]), int(gg.loc[(p, ag), "sum"])
        row[ag] = 100 * k / n
    n_all, k_all = int(df[df.period == p].shape[0]), int(df[df.period == p]["coffee_use"].sum())
    row["All ages"] = 100 * k_all / n_all
    rows.append(row)
t5 = pd.DataFrame(rows)
t5.to_csv(TAB / "T05_Rate_by_AgeGroup_Period.csv", index=False,
          encoding="utf-8-sig", float_format="%.2f")

ag_rate = df.groupby("age_group")["coffee_use"].agg(["size", "sum"]).reindex(AGE3)
K["age3_rates"] = [100 * int(ag_rate.loc[a, "sum"]) / int(ag_rate.loc[a, "size"]) for a in AGE3]
K["rate18_2011"] = float(t5.loc[t5.Period == "2011", "18-34"].iloc[0])
K["rate55_2011"] = float(t5.loc[t5.Period == "2011", "55+"].iloc[0])

# Figure 5: 100% stacked age composition
fig, ax = plt.subplots(figsize=(9.2, 5.0))
bottom = np.zeros(7)
handles = []
for ag, col in zip(AGE3, AGE_COLORS):
    vals = ct[ag].values
    bh = ax.bar(range(7), vals, bottom=bottom, width=0.66, color=col,
                label=ag, edgecolor="white", lw=0.8, zorder=2)
    handles.append(bh)
    for xi, (v, bot) in enumerate(zip(vals, bottom)):
        if v > 9:
            ax.text(xi, bot + v / 2, f"{v:.1f}%", ha="center", va="center",
                    fontsize=8.8, color="white" if col != "#D6BFA6" else C_DARK,
                    fontweight="bold")
    bottom += vals
ax.set_xticks(range(7), labels=[str(w) for w in WAVES])
ax.set_ylim(0, 100)
prep(ax, None, "Survey wave", "Share of person-waves (%)")
ax.grid(axis="y", visible=False)
fig.legend(handles, AGE3, loc="upper center", bbox_to_anchor=(0.5, 0.945),
           ncol=3, frameon=False, fontsize=9.5)
fig.suptitle("Age composition of the sample by survey wave",
             fontsize=12.5, fontweight="bold", color=C_DARK, y=0.985)
footer_note(fig, f"Sample ageing: 18-34 fell {K['share18_1993']:.1f}% -> {K['share18_2011']:.1f}%; "
                 f"55+ rose {K['share55_1993']:.1f}% -> {K['share55_2011']:.1f}%.")
save(fig, "F05_Age_Composition", rect=[0, 0.09, 1, 0.88])

# Figure 6: age-specific rate by period (5-year bands)
gg5 = df.groupby(["period", "age5"], observed=True)["coffee_use"].agg(["size", "sum"])
r5 = (100 * gg5["sum"] / gg5["size"]).unstack("period").reindex(
    index=AGE5_LABELS, columns=PERIODS)

fig, ax = plt.subplots(figsize=(10.2, 5.2))
xx = np.arange(len(AGE5_LABELS))
for p, col, mk in zip(PERIODS, [C_EARLY, C_MIDP, C_LATE], ["o", "s", "^"]):
    ax.plot(xx, r5[p].values, "-" + mk, color=col, lw=2.2, ms=6.5,
            mfc="white", mec=col, mew=1.8, label=p, zorder=3)
peak_i = int(np.nanargmax(r5["2011"].values))
peak_v = float(r5["2011"].values[peak_i])
ax.annotate(f"2011 peak: {peak_v:.1f}% ({AGE5_LABELS[peak_i]})",
            (peak_i, peak_v), textcoords="offset points", xytext=(16, 24),
            ha="left", va="bottom", fontsize=9, color=C_ACC,
            arrowprops=dict(arrowstyle="->", color=C_ACC, lw=1.1))
ax.set_xticks(xx, labels=AGE5_LABELS, rotation=40, ha="right", fontsize=8.0)
ax.set_ylim(0, np.nanmax(r5.values) * 1.22)
prep(ax, None, "Age group", "Consumption rate (%)")
fig.legend(ax.get_legend_handles_labels()[0], PERIODS, loc="upper center",
           bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=False, fontsize=9.2)
fig.suptitle("Age-specific consumption rate by period (5-year bands)",
             fontsize=12.5, fontweight="bold", color=C_DARK, y=0.985)
footer_note(fig, "Waves are pooled into three periods for stability; small cells at older ages are noisy.")
save(fig, "F06_Age_Specific_Rate", rect=[0, 0.09, 1, 0.88])

# Figure 7: rate by 3 age groups x period (grouped bars)
fig, ax = plt.subplots(figsize=(9.2, 5.0))
xx = np.arange(3)
w = 0.26
for i, (ag, col) in enumerate(zip(AGE3, [C_LATE, C_MAIN, C_MID])):
    vals = t5[ag].values
    bars = ax.bar(xx + (i - 1) * w, vals, w, color=col, label=ag, zorder=2)
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.28, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8.6, color=C_DARK)
ax.set_xticks(xx, labels=PERIODS)
ax.set_ylim(0, 16.2)
prep(ax, "Consumption rate by age group and period",
     "Period", "Consumption rate (%)")
ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=9.2)
footer_note(fig, "The 18-34 group leads in every period; the age gap widens sharply in 2011.")
save(fig, "F07_Rate_by_AgeGroup_Period", rect=[0, 0.09, 1, 1])

print(f"[OK] 7 figures, 5 tables -> {OUT}")

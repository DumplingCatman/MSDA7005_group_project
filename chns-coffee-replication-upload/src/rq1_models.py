"""RQ1: do income, education, occupation and urban residence predict coffee use?

Three logistic models are estimated on the 1993-2011 CHNS person-wave sample
(N = 67,397):

    M1: coffee_use ~ log_income
    M2: coffee_use ~ log_income + edu + occup
    M3: coffee_use ~ log_income + edu + occup + urban + age + female + WAVE

Reference categories: education = primary or below; occupation = agriculture;
wave = 1993; urban = rural; female = male. Standard errors are clustered by
community (COMMID). Coefficients are reported as odds ratios.

Four robustness checks are appended: income as quartiles instead of log income,
the working subsample only, excluding imputed household income, and clustering
by province (T1) instead of community.

This script reproduces the RQ1 member's original analysis
(`RQ1_analysis.py`), refactored to the package's data/output layout.

Outputs
-------
outputs/tables/T06_RQ1_logit_models.csv
outputs/tables/T06b_RQ1_robustness.csv
outputs/rq1_summary.txt
outputs/figures/RQ1_forest_plot.png
outputs/figures/RQ1_predicted_prob_income.png
outputs/figures/RQ1_rate_by_group.png
outputs/figures/RQ1_income_attenuation.png
outputs/figures/RQ1_education_gradient.png
"""

from __future__ import annotations

import re
import warnings

import matplotlib

matplotlib.use("Agg")  # headless backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .chns_utils import FIGURE_DIR, TABLE_DIR, ensure_dirs, load_analysis_data

warnings.filterwarnings("ignore", category=UserWarning)

# English labels used in figures and tables (same as the group report).
EDU_LABELS = {
    1: "Primary or below",
    2: "Junior high",
    3: "Senior high/vocational",
    4: "College or above",
}
OCCUP_LABELS = {
    1: "White collar/management",
    2: "Service",
    3: "Manual worker",
    4: "Agriculture/fishery",
    5: "Other occupation",
    6: "Retired",
    7: "Housework",
    8: "Not working/other",
}


def clean_term(t: str) -> str:
    """Turn statsmodels term names into readable labels."""
    if t == "Intercept":
        return "Intercept"
    if t == "log_income":
        return "Log income"
    if t == "urban":
        return "Urban (vs rural)"
    if t == "age":
        return "Age (years)"
    if t == "female":
        return "Female"
    m = re.match(r"C\(edu, Treatment\(reference=1\)\)\[T\.(\d)\]", t)
    if m:
        return "Education: " + EDU_LABELS[int(m.group(1))]
    m = re.match(r"C\(occup, Treatment\(reference=4\)\)\[T\.(\d)\]", t)
    if m:
        return "Occupation: " + OCCUP_LABELS[int(m.group(1))]
    m = re.match(r"C\(WAVE, Treatment\(reference=1993\)\)\[T\.(\d+)\]", t)
    if m:
        return "Wave " + m.group(1)
    return t


def fit_logit(formula: str, data: pd.DataFrame, cluster: str = "COMMID"):
    model = smf.logit(formula, data=data)
    return model.fit(
        disp=0,
        cov_type="cluster",
        cov_kwds={"groups": data[cluster].values},
    )


def ors_of(result) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "OR": np.exp(result.params),
            "CI_low": np.exp(result.conf_int().iloc[:, 0]),
            "CI_high": np.exp(result.conf_int().iloc[:, 1]),
            "p": result.pvalues,
        }
    )
    return out


def rate(series: pd.Series, group) -> pd.DataFrame:
    t = pd.DataFrame({"group": group, "drinks": series})
    return t.groupby("group")["drinks"].agg(["sum", "count"]).assign(
        rate=lambda x: x["sum"] / x["count"]
    )


def run() -> None:
    ensure_dirs()
    df = load_analysis_data()

    model_cols = [
        "coffee_use", "log_income", "edu", "occup", "urban",
        "age", "female", "WAVE", "COMMID", "T1", "income_q", "HHINCimp", "working",
    ]
    d = df[model_cols].dropna().copy()
    d["edu"] = d["edu"].astype(int)
    d["occup"] = d["occup"].astype(int)
    d["WAVE"] = d["WAVE"].astype(int)

    # --- Descriptive -------------------------------------------------------
    print("=== Descriptive ===")
    print("N =", len(d), "drinkers =", int(d.coffee_use.sum()),
          "rate =", round(d.coffee_use.mean(), 4))

    # --- Main model-building sequence --------------------------------------
    M1 = fit_logit("coffee_use ~ log_income", d)
    M2 = fit_logit(
        "coffee_use ~ log_income + C(edu, Treatment(reference=1)) "
        "+ C(occup, Treatment(reference=4))",
        d,
    )
    M3 = fit_logit(
        "coffee_use ~ log_income + C(edu, Treatment(reference=1)) "
        "+ C(occup, Treatment(reference=4)) + urban + age + female "
        "+ C(WAVE, Treatment(reference=1993))",
        d,
    )

    models = {"Model 1 (income)": M1, "Model 2 (+edu, occup)": M2,
              "Model 3 (+controls)": M3}

    tables = {name: ors_of(res) for name, res in models.items()}
    combined = pd.concat(tables, names=["Model", "term"]).reset_index()
    combined["Term"] = combined["term"].map(clean_term)
    combined = combined[["Model", "Term", "OR", "CI_low", "CI_high", "p"]]
    combined["OR (95% CI)"] = (
        combined["OR"].round(2).astype(str) + " ("
        + combined["CI_low"].round(2).astype(str) + ", "
        + combined["CI_high"].round(2).astype(str) + ")"
    )

    print("\n=== Model OR table ===")
    print(combined.to_string(index=False))

    # --- Robustness checks --------------------------------------------------
    def key_row(result, label):
        o = ors_of(result)
        row = o.loc["log_income"] if "log_income" in o.index else o.iloc[0]
        return {"spec": label, "OR": row["OR"], "CI_low": row["CI_low"],
                "CI_high": row["CI_high"], "p": row["p"]}

    robust = [key_row(M3, "Main (log income, cluster community)")]

    M_q = fit_logit(
        "coffee_use ~ C(income_q, Treatment(reference=1)) + C(edu, Treatment(reference=1)) "
        "+ C(occup, Treatment(reference=4)) + urban + age + female "
        "+ C(WAVE, Treatment(reference=1993))",
        d,
    )
    oq = ors_of(M_q)
    robust.append({
        "spec": "Income quartile 2 vs 1",
        "OR": oq.loc["C(income_q, Treatment(reference=1))[T.2]", "OR"],
        "CI_low": oq.loc["C(income_q, Treatment(reference=1))[T.2]", "CI_low"],
        "CI_high": oq.loc["C(income_q, Treatment(reference=1))[T.2]", "CI_high"],
        "p": oq.loc["C(income_q, Treatment(reference=1))[T.2]", "p"],
    })

    d_work = d[d.working == 1].copy()
    M_work = fit_logit(
        "coffee_use ~ log_income + C(edu, Treatment(reference=1)) "
        "+ C(occup, Treatment(reference=4)) + urban + age + female "
        "+ C(WAVE, Treatment(reference=1993))",
        d_work,
    )
    robust.append(key_row(M_work, "Working sample only"))

    d_noimp = d[d.HHINCimp == 0].copy()
    M_noimp = fit_logit(
        "coffee_use ~ log_income + C(edu, Treatment(reference=1)) "
        "+ C(occup, Treatment(reference=4)) + urban + age + female "
        "+ C(WAVE, Treatment(reference=1993))",
        d_noimp,
    )
    robust.append(key_row(M_noimp, "Exclude imputed income"))

    M_prov = fit_logit(
        "coffee_use ~ log_income + C(edu, Treatment(reference=1)) "
        "+ C(occup, Treatment(reference=4)) + urban + age + female "
        "+ C(WAVE, Treatment(reference=1993))",
        d,
        cluster="T1",
    )
    robust.append(key_row(M_prov, "Cluster by province"))

    robust_df = pd.DataFrame(robust)
    robust_df["OR (95% CI)"] = (
        robust_df["OR"].round(2).astype(str) + " ("
        + robust_df["CI_low"].round(2).astype(str) + ", "
        + robust_df["CI_high"].round(2).astype(str) + ")"
    )
    print("\n=== Robustness (log_income OR) ===")
    print(robust_df[["spec", "OR (95% CI)", "p"]].to_string(index=False))

    # --- Figures ------------------------------------------------------------
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Forest plot of the full model (M3).
    o3 = ors_of(M3).drop("Intercept", errors="ignore")
    o3["label"] = [clean_term(t) for t in o3.index]
    order = o3.sort_values("OR").index
    fig, ax = plt.subplots(figsize=(8, 9))
    ys = np.arange(len(order))
    ax.errorbar(o3.loc[order, "OR"], ys,
                xerr=[o3.loc[order, "OR"] - o3.loc[order, "CI_low"],
                      o3.loc[order, "CI_high"] - o3.loc[order, "OR"]],
                fmt="o", color="black", ecolor="grey", capsize=3)
    ax.axvline(1, color="red", linestyle="--", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels(o3.loc[order, "label"], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Odds ratio (log scale)")
    ax.set_title("RQ1: Correlates of coffee consumption (Model 3)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "RQ1_forest_plot.png", dpi=150)
    plt.close(fig)

    # 2. Predicted probability across income.
    income_grid = pd.DataFrame({
        "log_income": np.linspace(d.log_income.min(), d.log_income.max(), 100),
        "edu": 1, "occup": 4, "urban": 0, "age": d.age.median(),
        "female": 0, "WAVE": 2011,
    })
    income_grid["pr"] = M3.predict(income_grid)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(income_grid["log_income"], income_grid["pr"], lw=2, color="steelblue")
    ax.set_xlabel("log household income per capita (CPI-adjusted)")
    ax.set_ylabel("Predicted probability of drinking coffee")
    ax.set_title("Income gradient in coffee consumption")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "RQ1_predicted_prob_income.png", dpi=150)
    plt.close(fig)

    # 3. Coffee rate by education, occupation, urban/rural.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    groups = [
        (d.edu.map(EDU_LABELS), "Education"),
        (d.occup.map(OCCUP_LABELS), "Occupation"),
        (d.urban.map({0: "Rural", 1: "Urban"}), "Residence"),
    ]
    for ax, (g, title) in zip(axes, groups):
        r = rate(d.coffee_use, g)["rate"].sort_values()
        r.plot(kind="barh", ax=ax, color="steelblue")
        ax.set_title(title)
        ax.set_xlabel("Drinking rate")
        ax.set_xlim(0, r.max() * 1.15)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "RQ1_rate_by_group.png", dpi=150)
    plt.close(fig)

    # 4. Income OR attenuation across models.
    def income_or_ci(result):
        o = np.exp(result.params["log_income"])
        lo, hi = np.exp(result.conf_int().loc["log_income"])
        return o, lo, hi

    inc = pd.DataFrame(
        [income_or_ci(m) for m in (M1, M2, M3)],
        columns=["OR", "lo", "hi"],
        index=["M1: income only", "M2: +education, occupation", "M3: +controls"],
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(len(inc))
    ax.errorbar(x, inc["OR"], yerr=[inc["OR"] - inc["lo"], inc["hi"] - inc["OR"]],
                fmt="-o", color="steelblue", capsize=5, lw=2)
    ax.set_xticks(x)
    ax.set_xticklabels(inc.index)
    ax.set_ylabel("Odds ratio (log income)")
    ax.set_title("Income effect attenuates as education, occupation and controls are added")
    ax.set_ylim(0, inc["hi"].max() + 0.4)
    for i, (_, row) in enumerate(inc.iterrows()):
        ax.annotate(f"{row['OR']:.2f}", (i, row["OR"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "RQ1_income_attenuation.png", dpi=150)
    plt.close(fig)

    # 5. Education OR gradient.
    edu_idx = [
        "C(edu, Treatment(reference=1))[T.2]",
        "C(edu, Treatment(reference=1))[T.3]",
        "C(edu, Treatment(reference=1))[T.4]",
    ]
    edu_labels = ["Primary or below", "Junior high", "Senior high/vocational", "College or above"]
    edu_or = [1.0]
    edu_lo = [1.0]
    edu_hi = [1.0]
    for t in edu_idx:
        edu_or.append(float(np.exp(M3.params[t])))
        edu_lo.append(float(np.exp(M3.conf_int().loc[t, 0])))
        edu_hi.append(float(np.exp(M3.conf_int().loc[t, 1])))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(4)
    ax.errorbar(x, edu_or,
                yerr=[np.array(edu_or) - np.array(edu_lo),
                      np.array(edu_hi) - np.array(edu_or)],
                fmt="-o", color="darkorange", capsize=5, lw=2)
    ax.set_xticks(x)
    ax.set_xticklabels(edu_labels)
    ax.set_ylabel("Odds ratio (vs primary or below)")
    ax.set_title("Education gradient in coffee consumption (M3)")
    for xi, yi in zip(x, edu_or):
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "RQ1_education_gradient.png", dpi=150)
    plt.close(fig)

    # --- Save tabular outputs ----------------------------------------------
    combined.to_csv(TABLE_DIR / "T06_RQ1_logit_models.csv", index=False)
    robust_df.to_csv(TABLE_DIR / "T06b_RQ1_robustness.csv", index=False)
    with open(FIGURE_DIR.parent / "rq1_summary.txt", "w", encoding="utf-8") as fh:
        fh.write("RQ1: correlates of coffee consumption (N = %d, drinkers = %d)\n\n" % (len(d), int(d.coffee_use.sum())))
        fh.write(M3.summary().as_text())

    print("\nSaved RQ1 outputs to", FIGURE_DIR.parent)


if __name__ == "__main__":
    run()

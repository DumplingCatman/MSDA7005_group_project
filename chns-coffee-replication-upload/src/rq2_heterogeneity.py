"""RQ2: do the social gradients in coffee use differ by age group?

Two complementary strategies are used, following the RQ2 member's original
script (`RQ2_analysis.py`):

1. Interaction model. Add age-group x (income, education, urban residence,
   occupation) interactions to the main-effects model, estimated as a
   generalised linear model with a logit link and standard errors clustered by
   individual (IDind). The model also controls for wave, province (T1), sex
   and group-mean-centred age (`age_within`). A likelihood-ratio test compares
   the model with and without the interaction terms; joint Wald tests locate
   which gradient varies by age group. Occupation is collapsed to five
   categories (1-4 keep their labels, 5-8 -> "other / not working").

2. Stratified models. Re-estimate the main-effects model separately in the
   18-34, 35-54 and 55+ subsamples and compare the odds ratios across groups.

Outputs
-------
outputs/tables/T07_RQ2_interaction_tests.csv
outputs/tables/T08_RQ2_stratified_odds_ratios.csv
outputs/tables/T09_RQ2_descriptive_joint.csv
outputs/rq2_summary.txt
outputs/figures/RQ2_descriptive_heatmap.png
outputs/figures/RQ2_forest_plot.png
outputs/figures/RQ2_predicted_probability.png
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from statsmodels.genmod.families import Binomial

from .chns_utils import AGE3, FIGURE_DIR, TABLE_DIR, add_derived, ensure_dirs, load_analysis_data

warnings.filterwarnings("ignore", category=UserWarning)

AGE_REFERENCE = "18-34"
AGE_COLORS = {"18-34": "#d62728", "35-54": "#1f77b4", "55+": "#2ca02c"}
AGE_MARKERS = {"18-34": "o", "35-54": "s", "55+": "^"}

AGE_TERM = f"C(age_group, Treatment(reference='{AGE_REFERENCE}'))"
OCC_TERM = "C(occupation, Treatment(reference=3))"
WAVE_TERM = "C(WAVE, Treatment(reference=1993))"
PROVINCE_TERM = "C(T1)"

CONTROL_TERMS = ["female", "age_within", WAVE_TERM, PROVINCE_TERM]


def _glm(formula: str, data: pd.DataFrame):
    """GLM with logit link and standard errors clustered by individual (IDind)."""
    return smf.glm(formula, data=data, family=Binomial()).fit(
        cov_type="cluster",
        cov_kwds={"groups": data["IDind"]},
    )


def joint_wald(result, keys: list[str]) -> tuple[float, int, float]:
    b = result.params[keys].values
    v = result.cov_params().loc[keys, keys].values
    stat = float(b @ np.linalg.inv(v) @ b)
    q = len(keys)
    return stat, q, float(stats.chi2.sf(stat, q))


def interaction_tests(df: pd.DataFrame) -> pd.DataFrame:
    formula_main = " + ".join([
        "coffee_use ~", AGE_TERM, "log_income_z", "edu", OCC_TERM, "urban",
        *CONTROL_TERMS,
    ])
    interaction_terms = [
        f"log_income_z:{AGE_TERM}",
        f"edu:{AGE_TERM}",
        f"urban:{AGE_TERM}",
        f"{OCC_TERM}:{AGE_TERM}",
    ]
    formula_full = formula_main + " + " + " + ".join(interaction_terms)

    main_res = _glm(formula_main, df)
    full_res = _glm(formula_full, df)

    lr = 2 * (full_res.llf - main_res.llf)
    df_diff = int(round(full_res.df_model - main_res.df_model))
    rows = [{
        "test": "Overall likelihood-ratio test (interaction terms)",
        "statistic": lr,
        "df": df_diff,
        "p_value": float(stats.chi2.sf(lr, df_diff)),
    }]
    terms = list(full_res.params.index)
    for label, needle in [
        ("Joint Wald: income x age group", "log_income_z:"),
        ("Joint Wald: education x age group", "edu:C(age_group"),
        ("Joint Wald: urban x age group", "urban:C(age_group"),
        ("Joint Wald: occupation x age group", "C(occupation"),
    ]:
        keys = [t for t in terms if ":" in t and needle in t]
        stat, q, p = joint_wald(full_res, keys)
        rows.append({"test": label, "statistic": stat, "df": q, "p_value": p})
    return pd.DataFrame(rows)


def stratified_models(df: pd.DataFrame) -> pd.DataFrame:
    formula = " + ".join([
        "coffee_use ~", "log_income_z", "edu", OCC_TERM, "urban", *CONTROL_TERMS,
    ])
    rows = []
    for ag in AGE3:
        sub = df[df["age_group"] == ag].copy()
        res = _glm(formula, sub)
        conf = res.conf_int()
        for term, key, label in [
            ("log_income_z", "income", "Income (per 1 SD)"),
            ("edu", "edu", "Education (per level)"),
            ("urban", "urban", "Urban vs Rural"),
            ("C(occupation, Treatment(reference=3))[T.1]", "white", "White-collar vs Manual"),
            ("C(occupation, Treatment(reference=3))[T.2]", "service", "Services vs Manual"),
            ("C(occupation, Treatment(reference=3))[T.4]", "agri", "Agriculture vs Manual"),
            ("C(occupation, Treatment(reference=3))[T.5]", "other", "Other/not working vs Manual"),
        ]:
            rows.append({
                "age_group": ag,
                "predictor": label,
                "key": key,
                "odds_ratio": float(np.exp(res.params[term])),
                "ci_low": float(np.exp(conf.loc[term, 0])),
                "ci_high": float(np.exp(conf.loc[term, 1])),
                "p_value": float(res.pvalues[term]),
                "n_obs": int(res.nobs),
            })
    out = pd.DataFrame(rows)
    return out


def descriptive_joint(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["income_q_label"] = d["income_q"].map(
        {1: "Q1 (lowest)", 2: "Q2", 3: "Q3", 4: "Q4 (highest)"})
    d["urban_label"] = d["urban"].map({0: "Rural", 1: "Urban"})
    d["edu_label_en"] = d["edu"].map(
        {1: "Primary or below", 2: "Junior high", 3: "Senior high", 4: "College or above"})
    d["occ5_label"] = d["occupation"].map(
        {1: "White-collar / manager", 2: "Service", 3: "Manual worker",
         4: "Agriculture / fishery", 5: "Other / not working"})
    strats = {
        "Household income quartile": ("income_q_label",
                                      ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]),
        "Education": ("edu_label_en",
                      ["Primary or below", "Junior high", "Senior high", "College or above"]),
        "Occupation (5 groups)": ("occ5_label",
                                  ["White-collar / manager", "Service", "Manual worker",
                                   "Agriculture / fishery", "Other / not working"]),
        "Residence": ("urban_label", ["Rural", "Urban"]),
    }
    rows = []
    for strat_name, (col, order) in strats.items():
        for cat in order:
            row = {"stratifier": strat_name, "category": str(cat)}
            for ag in AGE3 + ["All"]:
                sub = d if ag == "All" else d[d["age_group"] == ag]
                cell = sub[sub[col] == cat]
                row[ag] = round(100 * cell["coffee_use"].mean(), 2) if len(cell) else np.nan
                row[f"n_{ag}"] = int(len(cell))
            rows.append(row)
    return pd.DataFrame(rows)


def _figures(df: pd.DataFrame, full_res) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "figure.dpi": 160,
    })

    # 1. Descriptive heatmap: consumption rate by age group and stratifier.
    descriptive = []
    for variable, categories, labels in [
        ("income_q", [1, 2, 3, 4], ["Income Q1\n(lowest)", "Income Q2", "Income Q3", "Income Q4\n(highest)"]),
        ("edu", [1, 2, 3, 4], ["Primary or less", "Junior high", "Senior high", "College+"]),
        ("occupation", [1, 2, 3, 4, 5], ["White-collar", "Services", "Manual", "Agriculture", "Other/not working"]),
        ("urban", [0, 1], ["Rural", "Urban"]),
    ]:
        for category, label in zip(categories, labels):
            row = {"Variable": variable, "Category": label}
            for ag in AGE3:
                sub = df[(df[variable] == category) & (df["age_group"] == ag)]
                row[ag] = 100 * sub["coffee_use"].mean()
            descriptive.append(row)
    descriptive = pd.DataFrame(descriptive)

    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    fig.suptitle("RQ2 Descriptive: Coffee Consumption Rate (%) by Age Group and Social Stratification",
                 fontsize=17, fontweight="bold", y=0.975)
    color_map = LinearSegmentedColormap.from_list(
        "coffee_heat", ["#f7f4ef", "#f6d9b0", "#e89b5a", "#c94c2b", "#8b1a0e"])
    panels = [("income_q", "A. Income Quartiles"), ("edu", "B. Education"),
              ("occupation", "C. Occupation"), ("urban", "D. Urban / Rural Residence")]
    for ax, (variable, title) in zip(axes.ravel(), panels):
        sub = descriptive[descriptive["Variable"] == variable]
        labels = sub["Category"].tolist()
        matrix = sub[AGE3].to_numpy(dtype=float)
        image = ax.imshow(matrix, cmap=color_map, vmin=0, vmax=20, aspect="auto")
        ax.set_xticks(range(3), AGE3, fontsize=11)
        ax.set_yticks(range(len(labels)), labels, fontsize=10)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        for i in range(len(labels)):
            for j in range(3):
                value = matrix[i, j]
                ax.text(j, i, f"{value:.2f}%", ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color="white" if value > 9 else "#222")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "RQ2_descriptive_heatmap.png",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Forest plot of stratified odds ratios.
    forest_items = [
        ("log_income_z", "Income (per 1 SD)"),
        ("edu", "Education (per level)"),
        ("urban", "Urban vs Rural"),
        ("C(occupation, Treatment(reference=3))[T.1]", "White-collar vs Manual"),
        ("C(occupation, Treatment(reference=3))[T.2]", "Services vs Manual"),
        ("C(occupation, Treatment(reference=3))[T.4]", "Agriculture vs Manual"),
        ("C(occupation, Treatment(reference=3))[T.5]", "Other/not working vs Manual"),
    ]
    forest_rows = []
    for term, label in forest_items:
        for ag in AGE3:
            sub = df[df["age_group"] == ag]
            res = _glm(" + ".join(["coffee_use ~", "log_income_z", "edu", OCC_TERM,
                                   "urban", *CONTROL_TERMS]), sub)
            ci = res.conf_int().loc[term]
            forest_rows.append({
                "Variable": label, "Age group": ag,
                "OR": np.exp(res.params[term]),
                "CI_low": np.exp(ci[0]), "CI_high": np.exp(ci[1]),
                "p": res.pvalues[term],
            })
    forest = pd.DataFrame(forest_rows)
    variable_order = {label: i for i, (_, label) in enumerate(forest_items)}
    forest["y_base"] = forest["Variable"].map(variable_order)

    fig, ax = plt.subplots(figsize=(16, 9))
    fig.suptitle("RQ2: Age Differences in Four Associations - Stratified Model Odds Ratios (95% CI)",
                 fontsize=17, fontweight="bold", y=0.975)
    y_offset = {"18-34": -0.25, "35-54": 0.0, "55+": 0.25}
    for _, row in forest.iterrows():
        y = row["y_base"] + y_offset[row["Age group"]]
        color = AGE_COLORS[row["Age group"]]
        ax.plot([row["CI_low"], row["CI_high"]], [y, y], color=color, linewidth=2, alpha=0.85)
        ax.plot([row["CI_low"], row["CI_low"]], [y - 0.06, y + 0.06], color=color, linewidth=1.5)
        ax.plot([row["CI_high"], row["CI_high"]], [y - 0.06, y + 0.06], color=color, linewidth=1.5)
        ax.scatter([row["OR"]], [y], color=color, marker=AGE_MARKERS[row["Age group"]],
                   s=70, zorder=3, edgecolor="white", linewidth=0.6)
        sig = "*" if row["p"] < 0.05 else ""
        ax.text(row["CI_high"] * 1.08, y, f"{row['OR']:.2f}{sig}",
                va="center", fontsize=8.5, color=color)
    ax.axvline(1, color="#333", linestyle="--", linewidth=1.2, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 12)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"], fontsize=10)
    ax.set_xlabel("Odds Ratio (log scale)   * p < 0.05", fontsize=12)
    ax.set_yticks(range(len(forest_items)), [label for _, label in forest_items], fontsize=11)
    ax.set_ylim(-0.7, len(forest_items) - 0.3)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    legend_handles = [plt.Line2D([0], [0], color=AGE_COLORS[ag], marker=AGE_MARKERS[ag],
                                 linewidth=2, label=ag, markersize=9) for ag in AGE3]
    ax.legend(handles=legend_handles, title="Age group", loc="lower right",
              fontsize=11, title_fontsize=11, frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "RQ2_forest_plot.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. Predicted probabilities by age group.
    baseline = df.iloc[[0]].copy()
    baseline["coffee_use"] = 0
    baseline["log_income_z"] = 0.0
    baseline["edu"] = 2
    baseline["occupation"] = 3
    baseline["urban"] = 0
    baseline["female"] = 0
    baseline["age_within"] = 0.0
    baseline["WAVE"] = int(df["WAVE"].mode()[0])
    baseline["T1"] = int(df["T1"].mode()[0])

    def predicted_probability(model, variable, values, base, age_group):
        probs = []
        for value in values:
            row = base.copy()
            row["age_group"] = age_group
            row[variable] = value
            prediction = model.predict(row)
            probs.append(float(np.asarray(prediction).ravel()[0]))
        return np.asarray(probs)

    income_quartile_z = df.groupby("income_q", observed=True)["log_income_z"].mean().to_dict()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("RQ2: Age Heterogeneity in Coffee Consumption - Predicted Probabilities by Age Group",
                 fontsize=16, fontweight="bold", y=0.98)
    configurations = [
        (axes[0, 0], "log_income_z", [income_quartile_z.get(q, 0) for q in [1, 2, 3, 4]],
         [1, 2, 3, 4], "A. By Income Quartile", "Income quartile (1 = lowest, 4 = highest)"),
        (axes[0, 1], "edu", [1, 2, 3, 4], [1, 2, 3, 4],
         "B. By Education", "Education (1 = primary, 4 = college+)"),
        (axes[1, 0], "urban", [0, 1], [0, 1],
         "C. By Urban / Rural Residence", "Residence (0 = rural, 1 = urban)"),
        (axes[1, 1], "occupation", [1, 2, 3, 4, 5], [1, 2, 3, 4, 5],
         "D. By Occupation", "Occupation"),
    ]
    tick_labels = {
        "B. By Education": ["Primary", "Junior\nhigh", "Senior\nhigh", "College+"],
        "C. By Urban / Rural Residence": ["Rural", "Urban"],
        "D. By Occupation": ["White-\ncollar", "Services", "Manual", "Agri-\nculture", "Other/\nnot working"],
    }
    for ax, variable, values, x_positions, title, xlabel in configurations:
        for ag in AGE3:
            probability = predicted_probability(full_res, variable, values, baseline, ag)
            ax.plot(x_positions, probability * 100, marker=AGE_MARKERS[ag],
                    color=AGE_COLORS[ag], linewidth=2, markersize=6, label=ag)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Predicted coffee consumption rate (%)", fontsize=10)
        if title in tick_labels:
            ax.set_xticks(x_positions, tick_labels[title])
        else:
            ax.set_xticks(x_positions)
        ax.legend(title="Age group", fontsize=8, title_fontsize=9)
        ax.grid(alpha=0.3)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURE_DIR / "RQ2_predicted_probability.png",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run() -> None:
    ensure_dirs()
    df = add_derived(load_analysis_data())

    # The member's models are fit on a subset with non-missing model columns.
    model_columns = ["IDind", "WAVE", "COMMID", "T1", "coffee_use", "log_income",
                     "edu", "occup", "urban", "age", "age_group", "female", "income_q"]
    d = df[model_columns].dropna().copy()
    for col in ["IDind", "WAVE", "COMMID", "T1", "coffee_use", "edu", "occup",
                "urban", "female", "income_q"]:
        d[col] = pd.to_numeric(d[col]).astype("int64")
    for col in ["log_income", "age"]:
        d[col] = pd.to_numeric(d[col]).astype("float64")
    d["age_group"] = d["age_group"].astype(str)
    d["log_income_z"] = (d["log_income"] - d["log_income"].mean()) / d["log_income"].std()
    d["occupation"] = d["occup"].map({1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 5, 7: 5, 8: 5}).astype("int64")
    d["age_within"] = d["age"] - d.groupby("age_group")["age"].transform("mean")

    # Recompute the interaction test on d (the analysis subset) and keep the
    # full model for the predicted-probability figures.
    formula_main = " + ".join(["coffee_use ~", AGE_TERM, "log_income_z", "edu",
                               OCC_TERM, "urban", *CONTROL_TERMS])
    interaction_terms = [f"log_income_z:{AGE_TERM}", f"edu:{AGE_TERM}",
                         f"urban:{AGE_TERM}", f"{OCC_TERM}:{AGE_TERM}"]
    formula_full = formula_main + " + " + " + ".join(interaction_terms)
    main_res = _glm(formula_main, d)
    full_res = _glm(formula_full, d)

    tests = interaction_tests(d)
    tests.to_csv(TABLE_DIR / "T07_RQ2_interaction_tests.csv", index=False,
                 encoding="utf-8-sig", float_format="%.4f")

    long = stratified_models(d)
    long.to_csv(TABLE_DIR / "T08_RQ2_stratified_odds_ratios.csv", index=False,
                encoding="utf-8-sig", float_format="%.4f")

    joint = descriptive_joint(d)
    joint.to_csv(TABLE_DIR / "T09_RQ2_descriptive_joint.csv", index=False,
                 encoding="utf-8-sig")

    lines = [
        "RQ2 heterogeneity by age group (GLM logit, SE clustered by individual)",
        "=" * 70,
        "",
        "Sample: %d person-years, %d drinkers (%.2f%%)" % (
            len(d), int(d.coffee_use.sum()), 100 * d.coffee_use.mean()),
        "",
        "1. Interaction tests (age group x social gradient)",
    ]
    for _, r in tests.iterrows():
        lines.append(f"   {r.test:<55s} stat={r.statistic:7.2f}  df={int(r.df):2d}  p={r.p_value:.4f}")
    lines += ["", "2. Stratified models: odds ratios by age group"]
    wide = long.pivot(index="predictor", columns="age_group", values="odds_ratio")[AGE3]
    lines.append(wide.round(2).to_string())
    lines += ["", "3. N per age group"]
    for ag in AGE3:
        lines.append(f"   {ag}: {int(long.loc[long.age_group == ag, 'n_obs'].iloc[0]):,}")
    lines.append("")
    (TABLE_DIR.parent / "rq2_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    _figures(d, full_res)
    print(f"[OK] RQ2 tables -> {TABLE_DIR}, figures -> {FIGURE_DIR}")


if __name__ == "__main__":
    run()

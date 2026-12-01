"""Student Performance Analysis: the whole project analysis as one script.

CS 122 Final Project, team #brokecode.

This script runs the same analysis as notebooks/Project_Assignment_02.ipynb
without Google Colab. It saves every table and figure to disk, so the report
and the slides can use the files directly. It also writes a short summary of
the main numbers (findings.md).

It adds a few checks that the notebook does not have:
  * a Kruskal-Wallis test across all four study-time groups,
  * Cohen's d effect sizes for the yes/no group comparisons,
  * bootstrap 95% confidence intervals for the unadjusted mean differences.

Usage (from the repository root):
    python src/analysis.py
    python src/analysis.py --data path/to/student-por.csv --out results
    python src/analysis.py --no-plots

The dataset is not stored in the repository. See data/README.md for how to
download student-por.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures to files; no window needed.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

STUDY_LABELS = {
    1: "Under 2 hours",
    2: "2–5 hours",
    3: "5–10 hours",
    4: "Over 10 hours",
}
ABSENCE_ORDER = ["0", "1–5", "6–10", "11+"]
RESOURCES = {
    "schoolsup": "School educational support",
    "internet": "Internet at home",
}
MODEL_FORMULA = (
    "G3 ~ C(studytime) + absences "
    "+ C(schoolsup) + C(internet) "
    "+ C(school) + C(failures) + C(address)"
)
FOCUS_TERMS = [
    "C(studytime)[T.2]",
    "C(studytime)[T.3]",
    "C(studytime)[T.4]",
    "C(schoolsup)[T.yes]",
    "C(internet)[T.yes]",
    "absences",
]
SEED = 122  # Fixed seed so the bootstrap gives the same answer every run.


# ---------------------------------------------------------------------------
# Loading and checks
# ---------------------------------------------------------------------------

def find_data(path_arg: str | None) -> Path:
    """Return the path of student-por.csv, trying the usual places."""
    candidates = [Path(path_arg)] if path_arg else []
    candidates += [
        Path("data/student-por.csv"),
        Path("student-por.csv"),
        Path("../data/student-por.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "student-por.csv not found. Download it as described in "
        "data/README.md and place it in data/, or pass --data."
    )


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    expected = {"studytime", "absences", "schoolsup", "internet",
                "school", "failures", "address", "G3"}
    missing_columns = expected - set(df.columns)
    if missing_columns:
        raise ValueError(f"Columns missing from the file: {sorted(missing_columns)}")
    return df


def data_checks(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "mean_G3": df["G3"].mean(),
        "median_G3": df["G3"].median(),
        "zero_G3": int((df["G3"] == 0).sum()),
    }


# ---------------------------------------------------------------------------
# Descriptive summaries
# ---------------------------------------------------------------------------

def grade_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    return df.groupby(by, observed=True)["G3"].agg(["count", "mean", "median", "std"])


def add_absence_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["absence_group"] = pd.cut(
        out["absences"], bins=[-1, 0, 5, 10, np.inf], labels=ABSENCE_ORDER
    )
    return out


def cohens_d(yes: pd.Series, no: pd.Series) -> float:
    """Cohen's d with a pooled standard deviation (yes minus no)."""
    n1, n2 = len(yes), len(no)
    pooled = np.sqrt(((n1 - 1) * yes.var(ddof=1) + (n2 - 1) * no.var(ddof=1)) / (n1 + n2 - 2))
    return (yes.mean() - no.mean()) / pooled


def bootstrap_mean_diff(a: pd.Series, b: pd.Series, reps: int = 5000) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for mean(a) - mean(b)."""
    rng = np.random.default_rng(SEED)
    a_values, b_values = a.to_numpy(), b.to_numpy()
    diffs = np.empty(reps)
    for i in range(reps):
        diffs[i] = (rng.choice(a_values, a_values.size).mean()
                    - rng.choice(b_values, b_values.size).mean())
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def group_differences(df: pd.DataFrame) -> pd.DataFrame:
    """Unadjusted mean differences with bootstrap CIs and effect sizes."""
    rows = []

    comparisons = {
        "Study 5–10 h minus under 2 h": (
            df.loc[df["studytime"] == 3, "G3"], df.loc[df["studytime"] == 1, "G3"]),
        "11+ absences minus 0–10": (
            df.loc[df["absences"] >= 11, "G3"], df.loc[df["absences"] <= 10, "G3"]),
    }
    for column, title in RESOURCES.items():
        comparisons[f"{title}: yes minus no"] = (
            df.loc[df[column] == "yes", "G3"], df.loc[df[column] == "no", "G3"])

    for name, (a, b) in comparisons.items():
        low, high = bootstrap_mean_diff(a, b)
        rows.append({
            "Comparison": name,
            "n (first group)": len(a),
            "n (second group)": len(b),
            "Mean difference": a.mean() - b.mean(),
            "Bootstrap 95% CI lower": low,
            "Bootstrap 95% CI upper": high,
            "Cohen's d": cohens_d(a, b),
        })
    return pd.DataFrame(rows).set_index("Comparison")


# ---------------------------------------------------------------------------
# Hypothesis tests and regression
# ---------------------------------------------------------------------------

def hypothesis_tests(df: pd.DataFrame) -> pd.DataFrame:
    """The notebook's four tests with a Holm correction."""
    rows = []
    for column in ["studytime", "absences"]:
        result = stats.spearmanr(df[column], df["G3"])
        rows.append({
            "Variable": column,
            "Test": "Spearman",
            "Effect measure": "Rank correlation",
            "Effect": result.statistic,
            "Raw p-value": result.pvalue,
        })
    for column in RESOURCES:
        yes = df.loc[df[column] == "yes", "G3"]
        no = df.loc[df[column] == "no", "G3"]
        result = stats.ttest_ind(yes, no, equal_var=False)
        rows.append({
            "Variable": column,
            "Test": "Welch t-test",
            "Effect measure": "Mean difference: yes - no",
            "Effect": yes.mean() - no.mean(),
            "Raw p-value": result.pvalue,
        })
    table = pd.DataFrame(rows)
    reject, adjusted, _, _ = multipletests(table["Raw p-value"], alpha=0.05, method="holm")
    table["Holm p-value"] = adjusted
    table["Reject null at 0.05"] = reject
    return table.set_index("Variable")


def kruskal_study_time(df: pd.DataFrame) -> dict:
    """Do the four study-time groups differ at all? (Extra check.)"""
    groups = [df.loc[df["studytime"] == k, "G3"] for k in sorted(STUDY_LABELS)]
    result = stats.kruskal(*groups)
    n = len(df)
    # Epsilon-squared effect size for Kruskal-Wallis.
    epsilon_sq = (result.statistic - len(groups) + 1) / (n - len(groups))
    return {"H": result.statistic, "p_value": result.pvalue, "epsilon_squared": epsilon_sq}


def fit_model(df: pd.DataFrame):
    return smf.ols(MODEL_FORMULA, data=df, missing="raise").fit(cov_type="HC3")


def model_table(model) -> pd.DataFrame:
    ci = model.conf_int(alpha=0.05)
    table = pd.DataFrame({
        "Estimate": model.params,
        "95% CI lower": ci[0],
        "95% CI upper": ci[1],
        "p-value": model.pvalues,
    })
    table.index.name = "Model term"
    return table


def sensitivity(df: pd.DataFrame, primary_model) -> tuple[pd.DataFrame, dict]:
    positive = df.loc[df["G3"] > 0]
    positive_model = fit_model(positive)
    table = pd.DataFrame({
        "All grades: estimate": primary_model.params,
        "Positive grades only: estimate": positive_model.params,
    }).loc[FOCUS_TERMS]
    rho = {
        "all": stats.spearmanr(df["absences"], df["G3"]).statistic,
        "positive": stats.spearmanr(positive["absences"], positive["G3"]).statistic,
        "n_positive": len(positive),
    }
    return table, rho


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def save_figures(df: pd.DataFrame, model, fig_dir: Path) -> list[Path]:
    sns.set_theme(style="whitegrid")
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    def save(fig, name):
        path = fig_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    # 1. Distribution of final grades.
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=df, x="G3", discrete=True, color="steelblue", ax=ax)
    ax.set(title="Distribution of Final Portuguese Grades",
           xlabel="Final grade (0–20)", ylabel="Number of students")
    ax.set_xticks(range(0, 21, 2))
    save(fig, "01_grade_distribution.png")

    # 2. Grades by study time.
    study = df.assign(study_hours=df["studytime"].map(STUDY_LABELS))
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=study, x="study_hours", y="G3",
                order=list(STUDY_LABELS.values()), color="lightsteelblue", ax=ax)
    ax.set(title="Final Grades by Weekly Study Time",
           xlabel="Reported weekly study time", ylabel="Final grade out of 20", ylim=(-1, 21))
    save(fig, "02_grades_by_study_time.png")

    # 3. Absences: scatter and groups.
    absence = add_absence_groups(df)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    sns.scatterplot(data=absence, x="absences", y="G3", alpha=0.35, s=30, ax=axes[0])
    axes[0].set(title="Recorded Absences and Final Grades",
                xlabel="Recorded absences", ylabel="Final grade out of 20", ylim=(-1, 21))
    sns.boxplot(data=absence, x="absence_group", y="G3", order=ABSENCE_ORDER,
                color="lightsteelblue", ax=axes[1])
    axes[1].set(title="Final Grades by Absence Group", xlabel="Recorded absences", ylabel="")
    save(fig, "03_absences.png")

    # 4. School support and internet.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (column, title) in zip(axes, RESOURCES.items()):
        sns.boxplot(data=df, x=column, y="G3", order=["no", "yes"],
                    color="lightsteelblue", ax=ax)
        ax.set(title=title, xlabel="Reported access: no / yes", ylabel="")
    axes[0].set(ylabel="Final grade out of 20", ylim=(-1, 21))
    save(fig, "04_support_and_internet.png")

    # 5. Adjusted effects with 95% CIs (new: one picture of the regression).
    table = model_table(model).loc[FOCUS_TERMS]
    labels = {
        "C(studytime)[T.2]": "Study 2–5 h (vs under 2 h)",
        "C(studytime)[T.3]": "Study 5–10 h (vs under 2 h)",
        "C(studytime)[T.4]": "Study over 10 h (vs under 2 h)",
        "C(schoolsup)[T.yes]": "School support: yes",
        "C(internet)[T.yes]": "Home internet: yes",
        "absences": "Per recorded absence",
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(table))[::-1]
    ax.errorbar(table["Estimate"], y,
                xerr=[table["Estimate"] - table["95% CI lower"],
                      table["95% CI upper"] - table["Estimate"]],
                fmt="o", color="steelblue", capsize=4)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[t] for t in table.index])
    ax.set(title="Adjusted Differences in Final Grade (95% CI, HC3)",
           xlabel="Grade points, holding the other model variables fixed")
    save(fig, "05_adjusted_effects.png")

    # 6. Regression diagnostics.
    resid = pd.DataFrame({"Fitted grade": model.fittedvalues, "Residual": model.resid})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.regplot(data=resid, x="Fitted grade", y="Residual", lowess=True,
                scatter_kws={"alpha": 0.35, "s": 25}, line_kws={"color": "darkorange"},
                ax=axes[0])
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set(title="Residuals Against Fitted Grades",
                xlabel="Fitted final grade", ylabel="Actual grade − fitted grade")
    sm.qqplot(resid["Residual"], line="s", ax=axes[1])
    axes[1].set_title("Normal Q–Q Plot of Residuals")
    save(fig, "06_regression_diagnostics.png")

    return saved


# ---------------------------------------------------------------------------
# Summary for the report
# ---------------------------------------------------------------------------

def write_findings(path: Path, checks: dict, diffs: pd.DataFrame, tests: pd.DataFrame,
                   kruskal: dict, model, sens_rho: dict) -> None:
    coef = model_table(model)

    def ci(term):
        row = coef.loc[term]
        return f"{row['Estimate']:.2f} (95% CI {row['95% CI lower']:.2f} to {row['95% CI upper']:.2f})"

    def diff(name):
        row = diffs.loc[name]
        d = row["Cohen's d"]
        return (f"{row['Mean difference']:+.2f} points "
                f"(bootstrap 95% CI {row['Bootstrap 95% CI lower']:+.2f} to "
                f"{row['Bootstrap 95% CI upper']:+.2f}; Cohen's d {d:+.2f})")

    lines = [
        "# Key numbers for the report",
        "",
        "Generated by `src/analysis.py`. Rerun the script to refresh this file.",
        "",
        "## Data",
        f"- {checks['rows']} students, {checks['columns']} columns, "
        f"{checks['missing_values']} missing values, {checks['duplicate_rows']} duplicate rows.",
        f"- Mean final grade {checks['mean_G3']:.2f} / 20, median {checks['median_G3']:.0f}; "
        f"{checks['zero_G3']} students have a final grade of 0.",
        "",
        "## Unadjusted differences",
        f"- Study 5–10 h vs under 2 h: {diff('Study 5–10 h minus under 2 h')}",
        f"- 11+ absences vs 0–10: {diff('11+ absences minus 0–10')}",
        f"- School support yes vs no: {diff('School educational support: yes minus no')}",
        f"- Home internet yes vs no: {diff('Internet at home: yes minus no')}",
        "",
        "## Tests (Holm-corrected across four tests)",
    ]
    for variable, row in tests.iterrows():
        verdict = "significant" if row["Reject null at 0.05"] else "not significant"
        lines.append(f"- {variable}: {row['Test']}, effect {row['Effect']:+.3f}, "
                     f"Holm p = {row['Holm p-value']:.2e} ({verdict}).")
    lines += [
        f"- Extra: Kruskal-Wallis across the four study-time groups, H = {kruskal['H']:.1f}, "
        f"p = {kruskal['p_value']:.2e}, epsilon² = {kruskal['epsilon_squared']:.3f}.",
        "",
        "## Adjusted model (OLS, HC3 robust errors)",
        f"- Students used: {int(model.nobs)}; R² = {model.rsquared:.3f}.",
        f"- Study 5–10 h vs under 2 h: {ci('C(studytime)[T.3]')}",
        f"- Per recorded absence: {ci('absences')}",
        f"- School support yes: {ci('C(schoolsup)[T.yes]')}",
        f"- Home internet yes: {ci('C(internet)[T.yes]')}",
        "",
        "## Sensitivity to zero grades",
        f"- Absence Spearman rho: {sens_rho['all']:.3f} with all grades, "
        f"{sens_rho['positive']:.3f} without the zero grades "
        f"({sens_rho['n_positive']} students).",
        "",
        "These are associations in observational data, not causes.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="Path to student-por.csv")
    parser.add_argument("--out", default="results", help="Folder for tables, figures and findings")
    parser.add_argument("--no-plots", action="store_true", help="Skip the figures")
    args = parser.parse_args()

    data_path = find_data(args.data)
    df = load_data(data_path)
    out_dir = Path(args.out)
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    checks = data_checks(df)
    print(f"Loaded {data_path}: {checks['rows']} rows, {checks['columns']} columns, "
          f"{checks['missing_values']} missing, {checks['duplicate_rows']} duplicates.")

    absence_df = add_absence_groups(df)
    tables = {
        "study_time_summary": grade_summary(df, "studytime"),
        "absence_summary": grade_summary(absence_df, "absence_group"),
        "school_support_summary": grade_summary(df, "schoolsup").reindex(["no", "yes"]),
        "internet_summary": grade_summary(df, "internet").reindex(["no", "yes"]),
    }
    diffs = group_differences(df)
    tests = hypothesis_tests(df)
    kruskal = kruskal_study_time(df)
    model = fit_model(df)
    sens_table, sens_rho = sensitivity(df, model)

    tables.update({
        "group_differences_bootstrap": diffs,
        "hypothesis_tests": tests,
        "adjusted_regression": model_table(model),
        "zero_grade_sensitivity": sens_table,
    })
    for name, table in tables.items():
        table.round(4).to_csv(table_dir / f"{name}.csv")
    print(f"Saved {len(tables)} tables to {table_dir}/")

    if not args.no_plots:
        figures = save_figures(df, model, out_dir / "figures")
        print(f"Saved {len(figures)} figures to {out_dir / 'figures'}/")

    write_findings(out_dir / "findings.md", checks, diffs, tests, kruskal, model, sens_rho)
    print(f"Saved the key numbers to {out_dir / 'findings.md'}")

    print("\nHypothesis tests (Holm-corrected):")
    print(tests[["Test", "Effect", "Holm p-value", "Reject null at 0.05"]].round(4).to_string())


if __name__ == "__main__":
    main()

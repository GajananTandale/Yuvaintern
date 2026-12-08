"""
Week 2: Statistical Analysis & Trend Identification
Input : cleaned_hr_data.csv (from Week 1)
Output: analysis_outputs.xlsx (raw statistical outputs), charts/*.png, analysis_results.json

Run:  python3 04_statistical_analysis.py

Note on imputed values: Week 1 filled some missing numbers with department medians
and flagged them in the *_Imputed columns. For every test below we drop the rows
where the tested columns were imputed, so the results are not affected by filled-in values.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

os.makedirs("charts", exist_ok=True)
df = pd.read_csv("cleaned_hr_data.csv")
R = {}  # results collected for the report

NUM = ["Age", "TenureYears", "Salary", "PerformanceRating", "TrainingHours", "AbsenceDays"]
BLUE, GREY, ORANGE = "#2a6f97", "#9aa5b1", "#d9822b"
sns.set_theme(style="whitegrid", font="DejaVu Sans")


def real(cols):
    """Rows where none of the given columns were imputed or missing (the 'real' observations)."""
    m = pd.Series(True, index=df.index)
    for c in cols:
        if f"{c}_Imputed" in df.columns:
            m &= ~df[f"{c}_Imputed"]
        m &= df[c].notna()
    return df[m]


# ----------------------------------------------------------------------
# 1. DESCRIPTIVE STATISTICS: central tendency, variability, distribution shape
# ----------------------------------------------------------------------
desc = df[NUM].describe().T
desc["median"] = df[NUM].median()
desc["variance"] = df[NUM].var()
desc["IQR"] = df[NUM].quantile(0.75) - df[NUM].quantile(0.25)
desc["skewness"] = df[NUM].skew()
desc["kurtosis"] = df[NUM].kurt()
desc["CV_%"] = desc["std"] / desc["mean"] * 100
desc = desc[["count", "mean", "median", "std", "variance", "min", "25%", "75%", "max", "IQR", "skewness", "kurtosis", "CV_%"]].round(2)
R["descriptive"] = desc.to_dict("index")

# Outliers by the 1.5 x IQR rule
out_rows = []
for c in NUM:
    q1, q3 = df[c].quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    out_rows.append({"Column": c, "LowerFence": round(lo, 1), "UpperFence": round(hi, 1), "Outliers": n_out,
                     "Outlier_%": round(n_out / df[c].notna().sum() * 100, 1)})
outliers = pd.DataFrame(out_rows)
R["outliers"] = outliers.to_dict("records")

# Categorical frequency tables
cat_tables = {}
for c in ["Department", "Gender", "Education", "Location", "EmploymentStatus", "PerformanceRating"]:
    vc = df[c].value_counts().rename("Count").to_frame()
    vc["Percent"] = (vc["Count"] / len(df) * 100).round(1)
    cat_tables[c] = vc
R["status_pct"] = cat_tables["EmploymentStatus"]["Percent"].to_dict()

# Group summaries
dept = df.groupby("Department").agg(Headcount=("EmployeeID", "count"), MeanSalary=("Salary", "mean"),
                                    MedianSalary=("Salary", "median"), MeanRating=("PerformanceRating", "mean"),
                                    MeanTraining=("TrainingHours", "mean"), MeanAbsence=("AbsenceDays", "mean")).round(1)
dept["AttritionRate_%"] = (df.assign(left=df.EmploymentStatus.isin(["Resigned", "Terminated"]))
                           .groupby("Department")["left"].mean() * 100).round(1)
R["dept"] = dept.to_dict("index")
R["overall_attrition"] = round(df.EmploymentStatus.isin(["Resigned", "Terminated"]).mean() * 100, 1)

# ----------------------------------------------------------------------
# 2. CORRELATION MATRIX (Pearson and Spearman)
# ----------------------------------------------------------------------
cm_df = df[NUM]
pearson = cm_df.corr(method="pearson").round(3)
spearman = cm_df.corr(method="spearman").round(3)
R["pearson"] = pearson.to_dict()

# ----------------------------------------------------------------------
# 3. INFERENTIAL TESTS (alpha = 0.05)
# ----------------------------------------------------------------------
tests = []


def add(name, question, method, stat, p, effect_name, effect, n, conclusion_extra=""):
    sig = p < 0.05
    tests.append({"Test": name, "Question": question, "Method": method, "Statistic": round(float(stat), 3),
                  "p_value": float(p), "Effect": f"{effect_name} = {effect:.3f}", "N": int(n),
                  "Significant(0.05)": "Yes" if sig else "No"})


# T1: salary vs tenure (Pearson + Spearman)
d = real(["Salary", "TenureYears"])
r, p = stats.pearsonr(d.TenureYears, d.Salary)
rs, ps = stats.spearmanr(d.TenureYears, d.Salary)
add("T1", "Do longer-serving employees earn more?", "Pearson correlation", r, p, "r", r, len(d))
R["T1_spearman"] = {"rho": round(rs, 3), "p": float(ps)}

# T2: rating vs training hours
d = real(["PerformanceRating", "TrainingHours"])
r, p = stats.pearsonr(d.TrainingHours, d.PerformanceRating)
add("T2", "Is more training linked to a higher performance rating?", "Pearson correlation", r, p, "r", r, len(d))
rs, ps = stats.spearmanr(d.TrainingHours, d.PerformanceRating)
R["T2_spearman"] = {"rho": round(rs, 3), "p": float(ps)}

# T3: rating vs absence
d = real(["PerformanceRating", "AbsenceDays"])
r, p = stats.pearsonr(d.AbsenceDays, d.PerformanceRating)
add("T3", "Do employees with more absence days get lower ratings?", "Pearson correlation", r, p, "r", r, len(d))

# T4: salary across departments (one-way ANOVA + Kruskal-Wallis check)
d = real(["Salary"])
d = d[d.Department != "Unknown"]
groups = [g.Salary.values for _, g in d.groupby("Department")]
F, p = stats.f_oneway(*groups)
grand = d.Salary.mean()
eta2 = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / ((d.Salary - grand) ** 2).sum()
add("T4", "Does average salary differ between departments?", "One-way ANOVA", F, p, "eta-squared", eta2, len(d))
H, pk = stats.kruskal(*groups)
R["T4_kruskal"] = {"H": round(H, 2), "p": float(pk)}

# T5: salary male vs female (Welch t-test)
d = real(["Salary"])
m = d[d.Gender == "Male"].Salary
f = d[d.Gender == "Female"].Salary
t, p = stats.ttest_ind(m, f, equal_var=False)
pooled = np.sqrt((m.var() + f.var()) / 2)
add("T5", "Is there a salary gap between male and female employees?", "Welch t-test", t, p,
    "Cohen's d", (m.mean() - f.mean()) / pooled, len(m) + len(f))
R["T5_means"] = {"male": round(m.mean()), "female": round(f.mean())}

# T6: performance rating Active vs left (Welch t-test)
d = real(["PerformanceRating"])
d = d[d.EmploymentStatus != "Unknown"]
act = d[d.EmploymentStatus == "Active"].PerformanceRating
left = d[d.EmploymentStatus != "Active"].PerformanceRating
t, p = stats.ttest_ind(act, left, equal_var=False)
pooled = np.sqrt((act.var() + left.var()) / 2)
add("T6", "Do employees who left have different ratings from those who stayed?", "Welch t-test", t, p,
    "Cohen's d", (act.mean() - left.mean()) / pooled, len(act) + len(left))
R["T6_means"] = {"active": round(act.mean(), 2), "left": round(left.mean(), 2)}

# T7: employment status vs department (chi-square test of independence)
d = df[(df.Department != "Unknown") & (df.EmploymentStatus != "Unknown")]
ct = pd.crosstab(d.Department, d.EmploymentStatus)
chi2, p, dof, _ = stats.chi2_contingency(ct)
v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
add("T7", "Is employment status related to department?", "Chi-square independence", chi2, p, "Cramer's V", v, ct.values.sum())

tests_df = pd.DataFrame(tests)
R["tests"] = tests

# ----------------------------------------------------------------------
# 4. CHARTS
# ----------------------------------------------------------------------
def save(name):
    plt.tight_layout()
    plt.savefig(f"charts/{name}.png", dpi=160)
    plt.close()


# C1 salary distribution
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(df.Salary / 1e5, bins=30, color=BLUE, edgecolor="white")
ax.axvline(df.Salary.mean() / 1e5, color=ORANGE, lw=2, label=f"Mean {df.Salary.mean()/1e5:.1f}")
ax.axvline(df.Salary.median() / 1e5, color="#333", lw=2, ls="--", label=f"Median {df.Salary.median()/1e5:.1f}")
ax.set_xlabel("Salary (INR lakh per year)"); ax.set_ylabel("Employees")
ax.set_title("Salary distribution is right-skewed"); ax.legend(frameon=False)
save("c1_salary_hist")

# C2 rating distribution
fig, ax = plt.subplots(figsize=(7, 3.6))
rc = df.PerformanceRating.value_counts().sort_index()
ax.bar(rc.index.astype(str), rc.values, color=BLUE)
for i, v in enumerate(rc.values):
    ax.text(i, v + 5, str(v), ha="center", fontsize=9)
ax.set_xlabel("Performance rating"); ax.set_ylabel("Employees"); ax.set_title("Most employees are rated 3 or 4")
save("c2_rating_bar")

# C3 salary by department
fig, ax = plt.subplots(figsize=(8, 4))
order = df[df.Department != "Unknown"].groupby("Department").Salary.median().sort_values(ascending=False).index
sns.boxplot(data=df[df.Department != "Unknown"], x="Department", y=df.Salary / 1e5, order=order,
            color=BLUE, fliersize=3, ax=ax)
ax.set_ylabel("Salary (INR lakh per year)"); ax.set_title("Salary by department")
save("c3_salary_box_dept")

# C4 tenure vs salary
d = real(["Salary", "TenureYears"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(d.TenureYears, d.Salary / 1e5, s=12, alpha=0.45, color=BLUE)
slope, icpt = np.polyfit(d.TenureYears, d.Salary / 1e5, 1)
xs = np.linspace(d.TenureYears.min(), d.TenureYears.max(), 50)
ax.plot(xs, slope * xs + icpt, color=ORANGE, lw=2, label=f"Trend: +{slope:.2f} lakh per year of service")
ax.set_xlabel("Tenure (years)"); ax.set_ylabel("Salary (INR lakh per year)")
ax.set_title("Salary rises with tenure"); ax.legend(frameon=False)
save("c4_tenure_salary_scatter")
R["slope_lakh_per_year"] = round(slope, 2)

# C5 correlation heatmap
fig, ax = plt.subplots(figsize=(6.4, 5))
sns.heatmap(pearson, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Pearson correlation matrix")
save("c5_corr_heatmap")

# C6 attrition by department
fig, ax = plt.subplots(figsize=(7, 3.8))
a = dept["AttritionRate_%"].drop("Unknown", errors="ignore").sort_values(ascending=False)
ax.bar(a.index, a.values, color=BLUE)
ax.axhline(R["overall_attrition"], color=ORANGE, ls="--", lw=2, label=f"Company average {R['overall_attrition']}%")
for i, v in enumerate(a.values):
    ax.text(i, v + 0.3, f"{v}%", ha="center", fontsize=9)
ax.set_ylabel("Left the company (%)"); ax.set_title("Attrition rate by department"); ax.legend(frameon=False)
save("c6_attrition_dept")

# ----------------------------------------------------------------------
# 5. EXPORT raw statistical outputs to Excel
# ----------------------------------------------------------------------
with pd.ExcelWriter("analysis_outputs.xlsx") as xw:
    desc.to_excel(xw, sheet_name="Descriptive")
    outliers.to_excel(xw, sheet_name="Outliers_IQR", index=False)
    dept.to_excel(xw, sheet_name="Department_Summary")
    pearson.to_excel(xw, sheet_name="Pearson_Corr")
    spearman.to_excel(xw, sheet_name="Spearman_Corr")
    tests_df.to_excel(xw, sheet_name="Hypothesis_Tests", index=False)
    r0 = 0
    for name, t_ in cat_tables.items():
        t_.to_excel(xw, sheet_name="Frequencies", startrow=r0)
        r0 += len(t_) + 3
    ct.to_excel(xw, sheet_name="Status_by_Dept")

json.dump(R, open("analysis_results.json", "w"), indent=1, default=float)
pd.set_option("display.width", 200)
print(desc.to_string()); print(); print(outliers.to_string(index=False)); print()
print(dept.to_string()); print()
print(tests_df.to_string(index=False)); print()
print({k: R[k] for k in ["T1_spearman", "T2_spearman", "T4_kruskal", "T5_means", "T6_means", "slope_lakh_per_year", "overall_attrition"]})

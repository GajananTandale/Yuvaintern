"""
Week 3: Data Visualization & Reporting
Input : cleaned_hr_data.csv (Week 1)
Output: hr_dashboard.html          interactive dashboard (open in any browser, no internet needed)
        dashboard_static.png       one-page static version of the dashboard
        charts_w3/*.png            individual annotated charts used in the report
        w3_numbers.json            every number quoted in the report

Run:  python3 05_dashboard.py

Design rules used for every chart
  - One message per chart, stated in the title.
  - One main colour (blue); orange only for what the reader should look at.
  - Direct labels on bars instead of legends where possible.
  - Colours are never the only signal (values are printed on the bars).
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

os.makedirs("charts_w3", exist_ok=True)
df = pd.read_csv("cleaned_hr_data.csv")
df = df[df.Department != "Unknown"].copy()          # 0 rows removed in this dataset; kept as a safety rule
df["Left"] = df.EmploymentStatus.isin(["Resigned", "Terminated"])

BLUE, LIGHT, ORANGE, INK, MUTED = "#2a6f97", "#a9c7dc", "#d9822b", "#1f2933", "#52606D"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bfc7d1", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlecolor": INK})
N = {}  # numbers for the report

# ----------------------------------------------------------------- headline numbers
N["headcount"] = int(len(df))
N["median_salary"] = int(df.Salary.median())
N["mean_rating"] = round(df.PerformanceRating.mean(), 2)
N["attrition_pct"] = round(df.Left.mean() * 100, 1)
N["median_tenure"] = round(df.TenureYears.median(), 1)
N["avg_training"] = round(df.TrainingHours.mean(), 1)
N["avg_absence"] = round(df.AbsenceDays.mean(), 1)

dept = df.groupby("Department").agg(Headcount=("EmployeeID", "count"), MedSalary=("Salary", "median"),
                                    Attr=("Left", "mean"), Rating=("PerformanceRating", "mean"))
dept["Attr"] *= 100
dept = dept.sort_values("MedSalary", ascending=False)
N["dept"] = {d: {"headcount": int(r.Headcount), "median_salary": int(r.MedSalary),
                 "attrition_pct": round(r.Attr, 1), "rating": round(r.Rating, 2)} for d, r in dept.iterrows()}
N["eng_vs_ops"] = round(dept.loc["Engineering", "MedSalary"] / dept.loc["Operations", "MedSalary"], 2)
N["eng_ops_gap"] = int(dept.loc["Engineering", "MedSalary"] - dept.loc["Operations", "MedSalary"])

# ----------------------------------------------------------------- chart builders (reused in dashboard)
def lakh(x):
    return f"{x/1e5:.1f}"


def ch_salary_dept(ax):
    d = dept.sort_values("MedSalary")
    cols = [ORANGE if x in ("Engineering", "Operations") else BLUE for x in d.index]
    ax.barh(d.index, d.MedSalary / 1e5, color=cols, height=0.62)
    for i, v in enumerate(d.MedSalary / 1e5):
        ax.text(v + 0.15, i, f"{v:.1f}", va="center", fontsize=9, color=INK)
    ax.axvline(df.Salary.median() / 1e5, color=MUTED, ls="--", lw=1)
    ax.set_ylim(-0.95, 5.5)
    ax.text(df.Salary.median() / 1e5 + 0.15, -0.8, f"company median {lakh(df.Salary.median())}", fontsize=8, color=MUTED)
    ax.set_xlabel("Median yearly salary (INR lakh)"); ax.set_xlim(0, 15)
    ax.set_title("Engineering earns the most, Operations the least", loc="left", fontsize=11)


def ch_tenure_band(ax):
    d = df[~df.Salary_Imputed & df.TenureYears.notna()].copy()
    bins = [0, 3, 6, 9, 12, 16]
    labels = ["0-3", "3-6", "6-9", "9-12", "12-16"]
    d["band"] = pd.cut(d.TenureYears, bins=bins, labels=labels, right=False)
    g = d.groupby("band", observed=True).Salary.median() / 1e5
    cnt = d.groupby("band", observed=True).size()
    ax.bar(g.index.astype(str), g.values, color=BLUE, width=0.62)
    for i, (v, c) in enumerate(zip(g.values, cnt.values)):
        ax.text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=9, color=INK)
        ax.text(i, 0.35, f"n={c}", ha="center", fontsize=7.5, color="white")
    ax.set_xlabel("Years of service"); ax.set_ylabel("Median salary (INR lakh)")
    ax.set_title("Pay climbs steadily with years of service", loc="left", fontsize=11)
    return g, cnt


SHORT = {"Engineering": "Eng.", "Finance": "Fin.", "Marketing": "Mktg", "Operations": "Ops", "HR": "HR", "Sales": "Sales"}


def ch_attrition(ax):
    d = dept.sort_values("Attr", ascending=False)
    ax.bar([SHORT[i] for i in d.index], d.Attr, color=[ORANGE if x == "Operations" else BLUE for x in d.index], width=0.62)
    for i, v in enumerate(d.Attr):
        ax.text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    ax.axhline(N["attrition_pct"], color=MUTED, ls="--", lw=1)
    ax.text(5.45, N["attrition_pct"] + 0.6, f"avg {N['attrition_pct']}%", fontsize=8, color=MUTED, ha="right")
    ax.set_ylabel("Employees who left (%)"); ax.set_ylim(0, 30)
    ax.set_title("Attrition differs little by department", loc="left", fontsize=11)
    ax.tick_params(axis="x", labelsize=8)


def ch_rating(ax):
    rc = df.PerformanceRating.value_counts().sort_index()
    ax.bar(rc.index.astype(str), rc.values, color=[LIGHT, LIGHT, BLUE, BLUE, LIGHT], width=0.62)
    for i, v in enumerate(rc.values):
        ax.text(i, v + 6, f"{v}", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, rc.max() * 1.12)
    ax.set_xlabel("Performance rating (1 = low, 5 = high)"); ax.set_ylabel("Employees")
    ax.set_title("Three in four employees are rated 3 or 4", loc="left", fontsize=11)


def ch_training(ax):
    d = df[~df.TrainingHours_Imputed & ~df.PerformanceRating_Imputed].copy()
    d["band"] = pd.cut(d.TrainingHours, [-1, 20, 30, 40, 100], labels=["0-20", "21-30", "31-40", "41+"])
    g = d.groupby("band", observed=True).PerformanceRating.mean()
    cnt = d.groupby("band", observed=True).size()
    ax.plot(g.index.astype(str), g.values, marker="o", color=BLUE, lw=2.5, ms=8)
    for i, v in enumerate(g.values):
        ax.text(i, v + 0.18, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_ylim(1, 5); ax.set_xlim(-0.4, 3.4); ax.axhline(3, color="#e3e8ee", lw=1, zorder=0)
    ax.set_xlabel("Training hours per year"); ax.set_ylabel("Average rating (scale 1-5)")
    ax.set_title("More training does not mean higher ratings", loc="left", fontsize=11)
    return g, cnt


def ch_headcount(ax):
    d = dept.sort_values("Headcount", ascending=False)
    ax.bar([SHORT[i] for i in d.index], d.Headcount, color=BLUE, width=0.62)
    for i, v in enumerate(d.Headcount):
        ax.text(i, v + 2.5, f"{v}", ha="center", fontsize=9, color=INK)
    ax.set_ylabel("Employees"); ax.set_ylim(0, 215)
    ax.set_title("Headcount is spread fairly evenly", loc="left", fontsize=11)
    ax.tick_params(axis="x", labelsize=8)


def ch_salary_hist(ax):
    ax.hist(df.Salary / 1e5, bins=28, color=BLUE, edgecolor="white")
    ax.axvline(df.Salary.median() / 1e5, color=ORANGE, lw=2)
    ax.text(df.Salary.median() / 1e5 + 0.2, ax.get_ylim()[1] * 0.92, f"median {lakh(df.Salary.median())}", color=ORANGE, fontsize=9, fontweight="bold")
    ax.set_xlabel("Yearly salary (INR lakh)"); ax.set_ylabel("Employees")
    ax.set_title("Most people earn 6-12 lakh; a few earn far more", loc="left", fontsize=11)


builders = {"w3_01_salary_by_department": (ch_salary_dept, (7, 3.8)),
            "w3_02_salary_by_tenure": (ch_tenure_band, (7, 3.8)),
            "w3_03_attrition_by_department": (ch_attrition, (7, 3.8)),
            "w3_04_rating_distribution": (ch_rating, (7, 3.8)),
            "w3_05_training_vs_rating": (ch_training, (7, 3.8)),
            "w3_06_headcount_by_department": (ch_headcount, (7, 3.8)),
            "w3_07_salary_distribution": (ch_salary_hist, (7, 3.8))}
for name, (fn, size) in builders.items():
    fig, ax = plt.subplots(figsize=size)
    r = fn(ax)
    plt.tight_layout(); plt.savefig(f"charts_w3/{name}.png", dpi=170); plt.close()
    if name.endswith("by_tenure"):
        N["tenure_band_median_lakh"] = {k: round(v, 1) for k, v in r[0].items()}
        N["tenure_band_n"] = {k: int(v) for k, v in r[1].items()}
    if name.endswith("training_vs_rating"):
        N["training_band_rating"] = {k: round(v, 2) for k, v in r[0].items()}
        N["training_band_n"] = {k: int(v) for k, v in r[1].items()}

rc = df.PerformanceRating.value_counts().sort_index()
N["rating_counts"] = {int(k): int(v) for k, v in rc.items()}
N["rating_34_pct"] = round(df.PerformanceRating.isin([3, 4]).mean() * 100, 1)
N["salary_p10_p90_lakh"] = [round(df.Salary.quantile(.1) / 1e5, 1), round(df.Salary.quantile(.9) / 1e5, 1)]
N["share_below_12_lakh"] = round((df.Salary < 12e5).mean() * 100, 1)

# ----------------------------------------------------------------- static one-page dashboard
fig = plt.figure(figsize=(16, 10), facecolor="white")
gs = GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.3, left=0.085, right=0.975, top=0.73, bottom=0.1)
fig.text(0.05, 0.945, "HR Dashboard", fontsize=22, fontweight="bold", color=INK)
fig.text(0.05, 0.915, "1,000 simulated employees  |  6 departments  |  all figures from the cleaned Week 1 dataset", fontsize=10.5, color=MUTED)
kpis = [("Employees", f"{N['headcount']:,}"), ("Median salary", f"INR {N['median_salary']/1e5:.1f} lakh"),
        ("Average rating", f"{N['mean_rating']:.2f} / 5"), ("Left the company", f"{N['attrition_pct']}%"),
        ("Median service", f"{N['median_tenure']} yrs")]
for i, (lab, val) in enumerate(kpis):
    ax = fig.add_axes([0.05 + i * 0.1865, 0.8, 0.175, 0.085])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#d5dde5")
    ax.set_facecolor("#f6f9fb")
    ax.text(0.06, 0.62, val, fontsize=17, fontweight="bold", color=BLUE, transform=ax.transAxes)
    ax.text(0.06, 0.2, lab, fontsize=10, color=MUTED, transform=ax.transAxes)
for (r, c), fn in zip([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],
                      [ch_salary_dept, ch_tenure_band, ch_attrition, ch_rating, ch_training, ch_headcount]):
    fn(fig.add_subplot(gs[r, c]))
fig.text(0.05, 0.012, "Orange marks the bars to look at first. Dashed lines show the company-wide figure. "
         "Simulated data: patterns illustrate the method, not a real company.", fontsize=9, color=MUTED)
plt.savefig("dashboard_static.png", dpi=130); plt.close()

# ----------------------------------------------------------------- interactive HTML dashboard
cols = ["Department", "Salary", "TenureYears", "PerformanceRating", "EmploymentStatus", "TrainingHours",
        "Salary_Imputed", "TrainingHours_Imputed", "PerformanceRating_Imputed"]
rows = []
for _, r in df[cols].iterrows():
    rows.append([r.Department, int(r.Salary), None if pd.isna(r.TenureYears) else float(r.TenureYears),
                 int(r.PerformanceRating), r.EmploymentStatus, int(r.TrainingHours),
                 int(r.Salary_Imputed), int(r.TrainingHours_Imputed or r.PerformanceRating_Imputed)])
HTML = open("dashboard_template.html", encoding="utf-8").read().replace("__DATA__", json.dumps(rows, separators=(",", ":")))
open("hr_dashboard.html", "w", encoding="utf-8").write(HTML)

json.dump(N, open("w3_numbers.json", "w"), indent=1)
print(json.dumps(N, indent=1))

"""
Step 3: Validate the cleaned dataset.

Reads cleaned_hr_data.csv fresh from disk (independent of the cleaning script)
and runs assertions + summary statistics.
Output: validation_summary.txt  (also printed)
"""
import pandas as pd

df = pd.read_csv("cleaned_hr_data.csv", parse_dates=["HireDate"])
out = []


def say(s=""):
    print(s)
    out.append(s)


checks = []


def check(name, passed, detail=""):
    checks.append((name, bool(passed), detail))


# ---------------- Integrity checks ----------------
check("No duplicate EmployeeID", df["EmployeeID"].is_unique, f"{df['EmployeeID'].duplicated().sum()} duplicates")
check("No fully duplicated rows", not df.duplicated().any())
check("Age within 18-70", df["Age"].between(18, 70).all(), f"min={df['Age'].min()}, max={df['Age'].max()}")
check("Salary > 0 and <= 5,000,000", df["Salary"].between(1, 5_000_000).all(),
      f"min={df['Salary'].min():,}, max={df['Salary'].max():,}")
check("PerformanceRating in 1-5", df["PerformanceRating"].between(1, 5).all())
check("TrainingHours >= 0", (df["TrainingHours"] >= 0).all())
check("AbsenceDays in 0-365", df["AbsenceDays"].between(0, 365).all())
check("No future hire dates", (df["HireDate"].dropna() <= "2025-12-31").all())
check("Gender in allowed set", df["Gender"].isin(["Male", "Female", "Other", "Unknown"]).all())
check("Department in allowed set",
      df["Department"].isin(["Engineering", "Sales", "Marketing", "HR", "Finance", "Operations", "Unknown"]).all())
check("EmploymentStatus in allowed set",
      df["EmploymentStatus"].isin(["Active", "Resigned", "Terminated", "Unknown"]).all())
check("Phone format +91-XXXXX-XXXXX (when present)",
      df["Phone"].dropna().str.fullmatch(r"\+91-\d{5}-\d{5}").all())
check("Email lower-case and well-formed", df["Email"].str.fullmatch(r"[a-z0-9._]+@company\.com").all())
check("Names have no stray whitespace", (df["FullName"] == df["FullName"].str.strip()).all())

# ---------------- Cross-attribute consistency ----------------
hire_age = df["Age"] - df["TenureYears"]
check("Age at hire >= 16 (age vs hire-date consistent)", (hire_age.dropna() >= 16).all(),
      f"{(hire_age.dropna() < 16).sum()} conflicts")
# Job title must belong to its department
valid = {"Engineering": ["Software Engineer", "Senior Software Engineer", "QA Engineer", "DevOps Engineer", "Engineering Manager"],
         "Sales": ["Sales Executive", "Account Manager", "Sales Manager"],
         "Marketing": ["Marketing Executive", "Content Strategist", "Marketing Manager"],
         "HR": ["HR Executive", "Recruiter", "HR Manager"],
         "Finance": ["Accountant", "Financial Analyst", "Finance Manager"],
         "Operations": ["Operations Associate", "Operations Analyst", "Operations Manager"]}
known = df[df["Department"] != "Unknown"]
mismatch = known.apply(lambda r: r["JobTitle"] not in valid[r["Department"]], axis=1).sum()
check("JobTitle consistent with Department", mismatch == 0, f"{mismatch} mismatches")
check("Tenure never negative", (df["TenureYears"].dropna() >= 0).all())

say("=" * 62)
say("VALIDATION RESULTS")
say("=" * 62)
for name, ok, detail in checks:
    say(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
say(f"\n{sum(c[1] for c in checks)}/{len(checks)} checks passed")

# ---------------- Missing values after cleaning ----------------
say("\n" + "=" * 62)
say("REMAINING MISSING VALUES (by design)")
say("=" * 62)
miss = df.isna().sum()
say(miss[miss > 0].to_string() if (miss > 0).any() else "None")

say("\n" + "=" * 62)
say("IMPUTATION FLAGS (rows where a value was imputed)")
say("=" * 62)
say(df[[c for c in df.columns if c.endswith("_Imputed")]].sum().to_string())

# ---------------- Summary statistics ----------------
say("\n" + "=" * 62)
say("NUMERIC SUMMARY STATISTICS")
say("=" * 62)
say(df[["Age", "TenureYears", "Salary", "PerformanceRating", "TrainingHours", "AbsenceDays"]]
    .describe().round(1).to_string())

say("\n" + "=" * 62)
say("HEADCOUNT & AVERAGE SALARY BY DEPARTMENT")
say("=" * 62)
g = df.groupby("Department").agg(Headcount=("EmployeeID", "count"), AvgSalary=("Salary", "mean"),
                                 AvgRating=("PerformanceRating", "mean")).round(1)
say(g.to_string())

say("\n" + "=" * 62)
say("CATEGORY DISTRIBUTIONS (%)")
say("=" * 62)
for c in ["Gender", "EmploymentStatus", "Education", "Location"]:
    say(f"\n{c}:")
    say((df[c].value_counts(normalize=True) * 100).round(1).to_string())

with open("validation_summary.txt", "w") as f:
    f.write("\n".join(out))

assert all(c[1] for c in checks), "Validation failed - see above"

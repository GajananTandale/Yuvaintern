"""
Step 1: Generate a simulated, realistic-but-messy HR dataset.

Why simulate? The task allows a simulated dataset. We create ~1,000 employee
records and then deliberately inject the kinds of data quality problems that
real HR exports contain, so the cleaning step has real work to do:
  - missing values (blank, 'N/A', 'null', '-')
  - duplicate records (exact and near-duplicate)
  - inconsistent formats (dates, gender, department, status, phone, case, whitespace)
  - wrong data types (salary as '$55,000', ratings as text)
  - impossible values (negative salary, future hire dates, age < 16, rating > 5)

A fixed random seed makes the output fully reproducible.
Output: raw_hr_data.csv
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

# ---------- Reference lists ----------
first_names = ["Aarav", "Priya", "Rohan", "Sneha", "Vikram", "Anjali", "Karan", "Neha", "Rahul", "Pooja",
               "Amit", "Divya", "Sanjay", "Meera", "Arjun", "Kavya", "Nikhil", "Isha", "Manish", "Riya",
               "John", "Emily", "Michael", "Sarah", "David", "Jessica", "Daniel", "Laura", "James", "Emma"]
last_names = ["Sharma", "Patel", "Singh", "Gupta", "Mehta", "Reddy", "Joshi", "Nair", "Kulkarni", "Iyer",
              "Verma", "Desai", "Kapoor", "Bose", "Rao", "Smith", "Johnson", "Brown", "Taylor", "Wilson"]
departments = {
    "Engineering": ["Software Engineer", "Senior Software Engineer", "QA Engineer", "DevOps Engineer", "Engineering Manager"],
    "Sales": ["Sales Executive", "Account Manager", "Sales Manager"],
    "Marketing": ["Marketing Executive", "Content Strategist", "Marketing Manager"],
    "HR": ["HR Executive", "Recruiter", "HR Manager"],
    "Finance": ["Accountant", "Financial Analyst", "Finance Manager"],
    "Operations": ["Operations Associate", "Operations Analyst", "Operations Manager"],
}
base_salary = {"Engineering": 900000, "Sales": 600000, "Marketing": 650000,
               "HR": 550000, "Finance": 700000, "Operations": 500000}
locations = ["Pune", "Mumbai", "Bengaluru", "Hyderabad", "Delhi", "Chennai"]
edu = ["High School", "Bachelor's", "Master's", "PhD"]

# ---------- Build the clean "truth" table ----------
rows = []
for i in range(N):
    dept = rng.choice(list(departments))
    title = rng.choice(departments[dept])
    hire = pd.Timestamp("2010-01-01") + pd.Timedelta(days=int(rng.integers(0, 365 * 15)))
    tenure = (pd.Timestamp("2025-12-31") - hire).days / 365.25
    # Age must be consistent with hire date: employee was at least 18 when hired
    age = int(min(60, 18 + tenure + rng.integers(0, 26)))
    mult = 1 + 0.35 * ("Manager" in title) + 0.15 * ("Senior" in title)
    salary = int(base_salary[dept] * mult * (1 + 0.04 * tenure) * rng.normal(1, 0.08))
    rows.append({
        "EmployeeID": f"E{1001 + i}",
        "FirstName": rng.choice(first_names),
        "LastName": rng.choice(last_names),
        "Gender": rng.choice(["Male", "Female", "Other"], p=[0.52, 0.45, 0.03]),
        "Age": age,
        "Department": dept,
        "JobTitle": title,
        "Location": rng.choice(locations),
        "HireDate": hire,
        "Education": rng.choice(edu, p=[0.1, 0.55, 0.3, 0.05]),
        "Salary": salary,
        "PerformanceRating": int(np.clip(round(rng.normal(3.4, 0.9)), 1, 5)),
        "TrainingHours": int(np.clip(rng.normal(30, 12), 0, 80)),
        "AbsenceDays": int(np.clip(rng.normal(6, 4), 0, 30)),
        "EmploymentStatus": rng.choice(["Active", "Resigned", "Terminated"], p=[0.82, 0.14, 0.04]),
    })
df = pd.DataFrame(rows)
df["Email"] = (df.FirstName.str.lower() + "." + df.LastName.str.lower() + df.EmployeeID.str[1:] + "@company.com")
df["Phone"] = [f"{rng.integers(70000, 99999)}{rng.integers(10000, 99999)}" for _ in range(N)]

# ---------- Inject data quality problems ----------
# Cast every column to object so any column can hold text tokens like 'N/A'
raw = df.copy().astype(object)

def pick(frac):
    return rng.choice(N, size=int(N * frac), replace=False)

# 1) Inconsistent date formats
fmts = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d %b %Y"]
for idx in range(N):
    raw.at[idx, "HireDate"] = df.at[idx, "HireDate"].strftime(fmts[rng.integers(0, len(fmts))])

# 2) Gender variants
gmap = {"Male": ["Male", "male", "M", "m", "MALE"], "Female": ["Female", "female", "F", "f", "FEMALE"],
        "Other": ["Other", "other", "Non-binary"]}
raw["Gender"] = [rng.choice(gmap[g]) for g in df.Gender]

# 3) Department variants + whitespace/case
dvar = {"Engineering": ["Engineering", "engineering", "Engg", "ENGINEERING", " Engineering "],
        "Sales": ["Sales", "sales", "SALES", "Sales "],
        "Marketing": ["Marketing", "marketing", "Mktg", "MARKETING"],
        "HR": ["HR", "hr", "Human Resources", "H.R."],
        "Finance": ["Finance", "finance", "FINANCE", "Fin"],
        "Operations": ["Operations", "operations", "Ops", "OPERATIONS"]}
raw["Department"] = [rng.choice(dvar[d]) for d in df.Department]

# 4) Employment status variants
svar = {"Active": ["Active", "active", "ACTIVE", "Act"], "Resigned": ["Resigned", "resigned", "Resign"],
        "Terminated": ["Terminated", "terminated", "TERMINATED"]}
raw["EmploymentStatus"] = [rng.choice(svar[s]) for s in df.EmploymentStatus]

# 5) Salary stored as text with symbols/commas
for idx in range(N):
    s = int(df.at[idx, "Salary"])
    style = rng.integers(0, 4)
    raw.at[idx, "Salary"] = [str(s), f"{s:,}", f"₹{s:,}", f"INR {s}"][style]

# 6) Performance rating as text sometimes
for idx in pick(0.08):
    raw.at[idx, "PerformanceRating"] = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}[int(df.at[idx, "PerformanceRating"])]

# 7) Phone formats
for idx in pick(0.4):
    p = df.at[idx, "Phone"]
    raw.at[idx, "Phone"] = rng.choice([f"+91-{p[:5]}-{p[5:]}", f"+91 {p}", f"{p[:5]} {p[5:]}"])

# 8) Name case / whitespace
for idx in pick(0.10):
    raw.at[idx, "FirstName"] = " " + str(raw.at[idx, "FirstName"]).upper() + " "
for idx in pick(0.10):
    raw.at[idx, "LastName"] = str(raw.at[idx, "LastName"]).lower()

# 9) Missing values (mix of tokens)
miss_tokens = [np.nan, "", "N/A", "null", "-", "NA"]
for col, frac in [("Age", 0.05), ("Salary", 0.04), ("PerformanceRating", 0.06), ("Education", 0.05),
                  ("Location", 0.03), ("TrainingHours", 0.07), ("AbsenceDays", 0.05), ("Gender", 0.02),
                  ("HireDate", 0.01), ("Phone", 0.06)]:
    for idx in pick(frac):
        raw.at[idx, col] = miss_tokens[rng.integers(0, len(miss_tokens))]

# 10) Impossible / outlier values
for idx in pick(0.01):
    raw.at[idx, "Age"] = int(rng.choice([-5, 8, 14, 150, 999]))
for idx in pick(0.01):
    raw.at[idx, "Salary"] = rng.choice(["-45000", "0", "99999999"])
for idx in pick(0.015):
    raw.at[idx, "PerformanceRating"] = int(rng.choice([0, 6, 9, 10]))
for idx in pick(0.01):
    raw.at[idx, "HireDate"] = "2031-05-14"           # future date
for idx in pick(0.01):
    raw.at[idx, "AbsenceDays"] = int(rng.choice([-3, 400]))

# 11) Duplicates: 30 exact + 20 near-duplicates (same ID, small formatting change)
exact = raw.sample(30, random_state=1)
near = raw.sample(20, random_state=2).copy()
near["FirstName"] = near["FirstName"].astype(str).str.upper()
near["Department"] = near["Department"].astype(str).str.lower()
raw = pd.concat([raw, exact, near], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)

raw.to_csv("raw_hr_data.csv", index=False)
print(f"Raw dataset written: {raw.shape[0]} rows x {raw.shape[1]} columns")

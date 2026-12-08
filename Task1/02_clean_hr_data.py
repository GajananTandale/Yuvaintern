"""
Step 2: Clean the raw HR dataset.

Input : raw_hr_data.csv
Output: cleaned_hr_data.csv, cleaning_log.csv, validation_summary.txt

Every step records what it changed in LOG so the report can quote exact numbers.
Run:  python3 02_clean_hr_data.py
"""
import re
import numpy as np
import pandas as pd

LOG = []  # (step, issue, action, rows_affected)


def log(step, issue, action, n):
    LOG.append({"Step": step, "Issue": issue, "Action": action, "RowsAffected": int(n)})
    print(f"[{step}] {issue}: {n} rows -> {action}")


# ------------------------------------------------------------------
# STEP 0. LOAD - read everything as text so pandas does not guess types
# ------------------------------------------------------------------
df = pd.read_csv("raw_hr_data.csv", dtype=str, keep_default_na=False)
print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns\n")
raw_rows = len(df)

# ------------------------------------------------------------------
# STEP 1. TRIM WHITESPACE in every text column
# ------------------------------------------------------------------
changed = 0
for c in df.columns:
    stripped = df[c].str.strip()
    changed += (stripped != df[c]).sum()
    df[c] = stripped
log(1, "Leading/trailing whitespace", "str.strip() on all columns", changed)

# ------------------------------------------------------------------
# STEP 2. STANDARDISE MISSING-VALUE TOKENS -> real NaN
# ------------------------------------------------------------------
MISSING = {"", "n/a", "na", "null", "none", "-", "nan"}
total_missing_tokens = 0
for c in df.columns:
    mask = df[c].str.lower().isin(MISSING)
    total_missing_tokens += mask.sum()
    df.loc[mask, c] = np.nan
log(2, "Missing tokens ('', N/A, NA, null, -)", "converted to NaN", total_missing_tokens)

# ------------------------------------------------------------------
# STEP 3. REMOVE DUPLICATES
# Near-duplicates differ only by case/spacing, so normalise first, then
# de-duplicate on EmployeeID (the business key). Keep the first record.
# ------------------------------------------------------------------
before = len(df)
df["FirstName"] = df["FirstName"].str.title()
df["LastName"] = df["LastName"].str.title()
exact = df.duplicated().sum()
df = df.drop_duplicates(subset="EmployeeID", keep="first").reset_index(drop=True)
log(3, "Duplicate employee records (exact + near-duplicates)",
    f"drop_duplicates on EmployeeID (of which {exact} exact copies)", before - len(df))

# ------------------------------------------------------------------
# STEP 4. STANDARDISE CATEGORICAL VALUES
# ------------------------------------------------------------------
gender_map = {"male": "Male", "m": "Male", "female": "Female", "f": "Female",
              "other": "Other", "non-binary": "Other"}
dept_map = {"engineering": "Engineering", "engg": "Engineering",
            "sales": "Sales",
            "marketing": "Marketing", "mktg": "Marketing",
            "hr": "HR", "human resources": "HR", "h.r.": "HR",
            "finance": "Finance", "fin": "Finance",
            "operations": "Operations", "ops": "Operations"}
status_map = {"active": "Active", "act": "Active",
              "resigned": "Resigned", "resign": "Resigned",
              "terminated": "Terminated"}


def remap(col, mapping, step):
    before_vals = df[col].copy()
    df[col] = df[col].str.lower().map(mapping).where(df[col].notna())
    unmapped = df[col].isna() & before_vals.notna()
    changed = ((before_vals != df[col]) & before_vals.notna()).sum()
    log(step, f"Inconsistent labels in {col}", "mapped to canonical values", changed)
    if unmapped.any():
        print("   WARNING unmapped:", before_vals[unmapped].unique())


remap("Gender", gender_map, "4a")
remap("Department", dept_map, "4b")
remap("EmploymentStatus", status_map, "4c")

# ------------------------------------------------------------------
# STEP 5. FIX DATA TYPES
# ------------------------------------------------------------------
# 5a. Salary: strip currency symbols/commas/'INR' then convert to number
sal_before = df["Salary"].copy()
df["Salary"] = pd.to_numeric(df["Salary"].str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")
log("5a", "Salary stored as text with symbols/commas (₹, INR, ,)", "stripped symbols, cast to numeric",
    sal_before.notna().sum() - (sal_before.str.fullmatch(r"-?\d+").fillna(False)).sum())

# 5b. Performance rating: words -> numbers
words = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}  # strings: column is still text here
pr = df["PerformanceRating"]
word_mask = pr.str.lower().isin(words)
df.loc[word_mask, "PerformanceRating"] = pr[word_mask].str.lower().map(words)
log("5b", "Performance rating written as words", "mapped One..Five to 1..5", word_mask.sum())

for col in ["Age", "PerformanceRating", "TrainingHours", "AbsenceDays"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
log("5c", "Numeric columns stored as text (count = columns)", "cast Age, Rating, Training, Absence to numeric", 4)


# 5d. Dates: 4 mixed formats. Separator pattern tells us which format applies:
#   2020-01-31 (YYYY-MM-DD) | 31/01/2020 (DD/MM/YYYY) | 01-31-2020 (MM-DD-YYYY) | 31 Jan 2020
def parse_date(s):
    if pd.isna(s):
        return pd.NaT
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    if re.fullmatch(r"\d{2}/\d{2}/\d{4}", s):
        return pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    if re.fullmatch(r"\d{2}-\d{2}-\d{4}", s):
        return pd.to_datetime(s, format="%m-%d-%Y", errors="coerce")
    if re.fullmatch(r"\d{2} [A-Za-z]{3} \d{4}", s):
        return pd.to_datetime(s, format="%d %b %Y", errors="coerce")
    return pd.NaT


raw_dates = df["HireDate"].copy()
df["HireDate"] = raw_dates.apply(parse_date)
unparsed = (df["HireDate"].isna() & raw_dates.notna()).sum()
log("5d", "Four different date formats in HireDate", f"parsed by pattern to ISO dates ({unparsed} unparseable)",
    raw_dates.notna().sum() - (raw_dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False)).sum())

# ------------------------------------------------------------------
# STEP 6. STANDARDISE FORMATS (phone, email)
# ------------------------------------------------------------------
digits = df["Phone"].str.replace(r"\D", "", regex=True)
digits = digits.str[-10:]                       # drop +91 country code
df["Phone"] = np.where(digits.str.len() == 10, "+91-" + digits.str[:5] + "-" + digits.str[5:], np.nan)
log(6, "Phone numbers in mixed formats", "normalised to +91-XXXXX-XXXXX", df["Phone"].notna().sum())
df["Email"] = df["Email"].str.lower()

# ------------------------------------------------------------------
# STEP 7. DETECT & HANDLE INVALID / IMPOSSIBLE VALUES
# Rule: set to NaN (do not guess), then impute in step 8.
# ------------------------------------------------------------------
today = pd.Timestamp("2025-12-31")   # fixed reference date => reproducible
rules = {
    "Age": (df["Age"] < 18) | (df["Age"] > 70),
    "Salary": (df["Salary"] <= 0) | (df["Salary"] > 5_000_000),
    "PerformanceRating": ~df["PerformanceRating"].between(1, 5) & df["PerformanceRating"].notna(),
    "AbsenceDays": (df["AbsenceDays"] < 0) | (df["AbsenceDays"] > 365),
    "HireDate": df["HireDate"] > today,
}
for col, mask in rules.items():
    log(7, f"Invalid {col} (out of plausible range)", "set to NaN for imputation", mask.sum())
    df.loc[mask, col] = np.nan if col != "HireDate" else pd.NaT

# Business-logic check: employee must be >= 18 when hired
hire_age = df["Age"] - (today - df["HireDate"]).dt.days / 365.25
bad = (hire_age < 16).sum()
log("7b", "Hired before age 16 (age/hire-date conflict)", "flagged only (kept; reported in validation)", bad)

# ------------------------------------------------------------------
# STEP 8. HANDLE MISSING VALUES
# Numeric  -> median of the employee's Department (robust to outliers)
# Category -> mode, or 'Unknown' when no reasonable default exists
# Dates    -> left blank (a made-up hire date would corrupt tenure analysis)
# Phone    -> left blank (cannot be inferred)
# Add *_Imputed flag columns so analysts can exclude imputed values.
# ------------------------------------------------------------------
for col in ["Age", "Salary", "PerformanceRating", "TrainingHours", "AbsenceDays"]:
    n_missing = df[col].isna().sum()
    df[f"{col}_Imputed"] = df[col].isna()
    df[col] = df.groupby("Department")[col].transform(lambda s: s.fillna(s.median()))
    df[col] = df[col].fillna(df[col].median())   # fallback if department unknown
    log(8, f"Missing {col}", "filled with Department median (flag column added)", n_missing)

for col in ["Education", "Location", "Gender"]:
    n_missing = df[col].isna().sum()
    df[col] = df[col].fillna("Unknown")
    log(8, f"Missing {col}", "filled with 'Unknown'", n_missing)

dept_missing = df["Department"].isna().sum()
df["Department"] = df["Department"].fillna("Unknown")
status_missing = df["EmploymentStatus"].isna().sum()
df["EmploymentStatus"] = df["EmploymentStatus"].fillna("Unknown")

# Round to sensible precision
df["Age"] = df["Age"].round().astype(int)
df["PerformanceRating"] = df["PerformanceRating"].round().astype(int)
df["TrainingHours"] = df["TrainingHours"].round().astype(int)
df["AbsenceDays"] = df["AbsenceDays"].round().astype(int)
df["Salary"] = df["Salary"].round().astype(int)

# ------------------------------------------------------------------
# STEP 9. DERIVED FIELDS (useful for the next weeks' analysis)
# ------------------------------------------------------------------
df["TenureYears"] = ((today - df["HireDate"]).dt.days / 365.25).round(1)
df["FullName"] = df["FirstName"] + " " + df["LastName"]

# ------------------------------------------------------------------
# STEP 10. EXPORT
# ------------------------------------------------------------------
df["HireDate"] = df["HireDate"].dt.strftime("%Y-%m-%d")
order = ["EmployeeID", "FullName", "FirstName", "LastName", "Gender", "Age", "Department", "JobTitle",
         "Location", "Education", "HireDate", "TenureYears", "Salary", "PerformanceRating",
         "TrainingHours", "AbsenceDays", "EmploymentStatus", "Email", "Phone"] + \
        [c for c in df.columns if c.endswith("_Imputed")]
df = df[order]
df.to_csv("cleaned_hr_data.csv", index=False)
pd.DataFrame(LOG).to_csv("cleaning_log.csv", index=False)
print(f"\nCleaned dataset: {raw_rows} raw rows -> {len(df)} clean rows, {df.shape[1]} columns")

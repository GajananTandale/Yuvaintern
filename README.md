# HR Analytics Internship Project

Work for the HR analytics internship, built with Python (pandas, numpy, scipy, seaborn, matplotlib).

| Week | Task | Folder |
|---|---|---|
| 1 | Data Collection & Preparation | `Week1_Data_Cleaning/` |
| 2 | Statistical Analysis & Trend Identification | `Week2_Statistical_Analysis/` |

The data is **simulated**, so results show how the methods work and do not describe a real company.

## Repository structure

```
hr-analytics-internship/
├── README.md
├── Week1_Data_Cleaning/
│   ├── 01_generate_raw_data.py
│   ├── 02_clean_hr_data.py
│   ├── 03_validate_clean_data.py
│   ├── raw_hr_data.csv
│   ├── cleaned_hr_data.csv
│   ├── cleaning_log.csv
│   ├── validation_summary.txt
│   └── HR_Data_Cleaning_Report.docx
└── Week2_Statistical_Analysis/
    ├── 04_statistical_analysis.py
    ├── cleaned_hr_data.csv
    ├── analysis_outputs.xlsx
    ├── charts/  (6 PNG files)
    └── Week2_Statistical_Analysis_Report.docx
```

---

## Week 1: Data Collection & Preparation

**Goal:** create an HR dataset, clean it, and check that it is ready for analysis.

**Raw data:** 1,050 simulated employee records with deliberately added problems.
**Cleaned data:** 1,000 unique records, 24 columns. **Validation:** 17 of 17 checks pass.

### Problems and how they were handled

| Problem | Handling |
|---|---|
| Missing values written as blank, N/A, NA, null, "-" | Converted to one missing marker |
| 50 duplicate rows (33 exact, 17 near-duplicates) | Removed using EmployeeID |
| Label variants (M / male / MALE, Engg / Engineering) | Mapped to one standard label |
| Salary stored as text with symbols | Symbols removed, converted to numbers |
| Four different date formats | Parsed by pattern, saved as YYYY-MM-DD |
| Mixed phone formats | Standardised to +91-XXXXX-XXXXX |
| Impossible values (age 150, rating 9, future hire dates) | Set to missing, then handled as missing |
| Missing numbers | Filled with department median, with `*_Imputed` flag columns |
| Missing categories | Filled with "Unknown" |
| Missing hire date / phone | Left blank on purpose |

### Files

| File | Purpose |
|---|---|
| `01_generate_raw_data.py` | Creates the simulated raw data (fixed seed 42) |
| `02_clean_hr_data.py` | Commented cleaning script |
| `03_validate_clean_data.py` | Validation checks and summary statistics |
| `raw_hr_data.csv` | Raw data with problems |
| `cleaned_hr_data.csv` | Final cleaned dataset |
| `cleaning_log.csv` | Every cleaning action with row counts |
| `validation_summary.txt` | Full validation output |
| `HR_Data_Cleaning_Report.docx` | Methodology report |

### How to run

```
cd Week1_Data_Cleaning
pip install pandas numpy
python 01_generate_raw_data.py
python 02_clean_hr_data.py
python 03_validate_clean_data.py
```

---

## Week 2: Statistical Analysis & Trend Identification

**Goal:** use statistics to find patterns, relationships and unusual values in the cleaned data.

### Methods

- Descriptive statistics: mean, median, standard deviation, IQR, skewness
- Outlier detection with the 1.5 x IQR rule
- Charts: histogram, bar chart, box plots, scatter plot, correlation heat map
- Seven hypothesis tests at the 5% level: Pearson correlation, one-way ANOVA (with Kruskal-Wallis check), Welch t-test, chi-square test
- Bonferroni correction for running several tests (cut-off 0.05 / 7 = 0.007)

### Main findings

- Department explains about 47.5% of salary differences; Engineering's median salary is about 1.8 times Operations'.
- Salary rises with tenure (r = 0.42), about INR 27,000 per year of service.
- Performance rating is not related to training hours or absence days.
- No salary gap between men and women in the raw averages (not adjusted for department or tenure).
- Attrition is about 19.4%, and differences between departments are not significant.
- Employees who left had slightly higher ratings (p = 0.044), but this does not hold after the Bonferroni correction, so it is treated as inconclusive.
- All 7 high-salary outliers are Engineering Managers with long service; they were kept.

### Files

| File | Purpose |
|---|---|
| `04_statistical_analysis.py` | Commented script that produces all results, charts and the Excel file |
| `cleaned_hr_data.csv` | Input data (copied from Week 1) |
| `analysis_outputs.xlsx` | Raw statistical outputs: descriptive statistics, outliers, correlations, test results, frequency tables |
| `charts/` | The 6 figures used in the report |
| `Week2_Statistical_Analysis_Report.docx` | Analysis report |

### How to run

```
cd Week2_Statistical_Analysis
pip install pandas numpy scipy seaborn matplotlib openpyxl
python 04_statistical_analysis.py
```

The scripts use fixed seeds and a fixed reference date (2025-12-31), so the results are the same on every run.

---

## Limitations

- The data is simulated, so findings are illustrative.
- Correlation does not show cause.
- Each test looks at one question at a time; a regression model would be a natural next step.
- Rows with values filled in during Week 1 are left out of the Week 2 tests.

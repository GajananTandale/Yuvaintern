"""
Week 4: HR Metrics & Predictive Analytics
HR question: can we predict which employees will leave (resign or be terminated)?

Input : cleaned_hr_data.csv (Week 1)
Output: attrition_model.joblib   saved final model (preprocessing + algorithm in one object)
        model_results.json       every number quoted in the report
        model_metrics.csv        test-set metrics for each model
        test_predictions.csv     predicted probability for every test employee
        charts_w4/*.png          ROC curve, confusion matrix, comparison and importance charts

Run:  python3 06_attrition_model.py
Needs: pandas, numpy, scikit-learn, matplotlib, joblib

Method in one paragraph
  1. Define the target (Left = Resigned or Terminated, Stayed = Active).
  2. Choose features, leaving out anything that would be unfair (gender, age) or meaningless (IDs, names).
  3. Split 80% train / 20% test BEFORE anything is fitted. The test set is only used once, at the end.
  4. Build a pipeline (fill gaps, scale numbers, encode categories) so every step is learned from training data only.
  5. Compare a do-nothing baseline, logistic regression, a decision tree and a random forest.
  6. Tune each model with 5-fold cross-validation on the training set only.
  7. Evaluate on the test set: ROC AUC, precision, recall, F1, confusion matrix, bootstrap confidence interval.
  8. Check honestly whether the result is better than chance (permutation test) and whether the pipeline
     can learn when a real pattern exists (sanity check).
"""
import json
import os
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, permutation_test_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42
os.makedirs("charts_w4", exist_ok=True)
R = {}

# ----------------------------------------------------------------------
# 1. LOAD DATA AND DEFINE THE TARGET
# ----------------------------------------------------------------------
df = pd.read_csv("cleaned_hr_data.csv")
df = df[df.EmploymentStatus.isin(["Active", "Resigned", "Terminated"])].copy()   # drop 'Unknown' status (none here)
df["Left"] = df.EmploymentStatus.isin(["Resigned", "Terminated"]).astype(int)
R["n_rows"] = int(len(df))
R["n_left"] = int(df.Left.sum())
R["left_rate_pct"] = round(df.Left.mean() * 100, 1)

# ----------------------------------------------------------------------
# 2. FEATURE ENGINEERING AND SELECTION
# ----------------------------------------------------------------------
# CompaRatio = salary divided by the median salary of the employee's department.
# Above 1 = paid more than department peers. A standard HR measure of pay fairness.
# It uses no information about the target, so it cannot leak the answer.
df["CompaRatio"] = df.Salary / df.groupby("Department").Salary.transform("median")
df["IsManager"] = df.JobTitle.str.contains("Manager").astype(int)       # seniority flag
df["IsSenior"] = df.JobTitle.str.contains("Senior").astype(int)

NUM = ["TenureYears", "Salary", "CompaRatio", "PerformanceRating", "TrainingHours", "AbsenceDays", "IsManager", "IsSenior"]
CAT = ["Department", "Education", "Location"]
# Deliberately NOT used:
#   Gender, Age         protected characteristics: using them to predict who leaves could lead to unfair decisions
#   EmployeeID, names, Email, Phone   identifiers that carry no real information
#   *_Imputed flags     data-quality markers, not employee characteristics
X, y = df[NUM + CAT], df["Left"]
R["features_numeric"], R["features_categorical"] = NUM, CAT

# ----------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT (stratified keeps the same share of leavers in both parts)
# ----------------------------------------------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
R["n_train"], R["n_test"] = int(len(X_tr)), int(len(X_te))
R["left_train"], R["left_test"] = int(y_tr.sum()), int(y_te.sum())

# ----------------------------------------------------------------------
# 4. PREPROCESSING PIPELINE (learned from training data only)
# ----------------------------------------------------------------------
def make_pre():
    return ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])


# ----------------------------------------------------------------------
# 5. MODELS AND TUNING GRIDS (class_weight balances the 80/20 imbalance)
# ----------------------------------------------------------------------
models = {
    "Baseline (always predict 'stayed')": (DummyClassifier(strategy="prior"), {}),
    "Logistic regression": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
                            {"clf__C": [0.01, 0.1, 1, 10]}),
    "Decision tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                      {"clf__max_depth": [2, 3, 5, 8], "clf__min_samples_leaf": [10, 30, 60]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                      {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [5, 20, 40]}),
}
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
fitted, tune_rows = {}, []
for name, (est, grid) in models.items():
    pipe = Pipeline([("pre", make_pre()), ("clf", est)])
    if grid:
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv5, n_jobs=-1).fit(X_tr, y_tr)
        best, params = gs.best_estimator_, gs.best_params_
        tune_rows.append({"Model": name, "BestParams": {k.replace("clf__", ""): v for k, v in params.items()},
                          "TuningCV_AUC": round(gs.best_score_, 3)})
    else:
        best = pipe.fit(X_tr, y_tr)
        tune_rows.append({"Model": name, "BestParams": {}, "TuningCV_AUC": 0.5})
    fitted[name] = best
R["tuning"] = tune_rows

# Repeated cross-validation (5 folds x 3 repeats) gives a more stable score and its spread
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
cv_scores = {n: cross_val_score(m, X_tr, y_tr, scoring="roc_auc", cv=rcv, n_jobs=-1) for n, m in fitted.items()}
R["cv_auc"] = {n: {"mean": round(s.mean(), 3), "std": round(s.std(), 3)} for n, s in cv_scores.items()}

# ----------------------------------------------------------------------
# 6. FINAL EVALUATION ON THE UNTOUCHED TEST SET
# ----------------------------------------------------------------------
rows, probs = [], {}
for name, m in fitted.items():
    p = m.predict_proba(X_te)[:, 1]
    pred = (p >= 0.5).astype(int)
    probs[name] = p
    rows.append({"Model": name, "Accuracy": accuracy_score(y_te, pred), "Precision": precision_score(y_te, pred, zero_division=0),
                 "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred, zero_division=0),
                 "ROC_AUC": roc_auc_score(y_te, p), "PR_AUC": average_precision_score(y_te, p)})
met = pd.DataFrame(rows).round(3)
met.to_csv("model_metrics.csv", index=False)
R["test_metrics"] = met.to_dict("records")

# Final model = the real model with the best cross-validated AUC (the baseline cannot be 'the model')
real = {n: s.mean() for n, s in cv_scores.items() if not n.startswith("Baseline")}
final_name = max(real, key=real.get)
final = fitted[final_name]
p_final = probs[final_name]
pred_final = (p_final >= 0.5).astype(int)
R["final_model"] = final_name
R["final_params"] = next(r["BestParams"] for r in tune_rows if r["Model"] == final_name)
tn, fp, fn, tp = confusion_matrix(y_te, pred_final).ravel()
R["confusion"] = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
R["baseline_accuracy_pct"] = round((y_te == 0).mean() * 100, 1)

# Bootstrap: how much could the test AUC move just from which 200 employees happened to be in the test set?
rng = np.random.default_rng(SEED)
yt = y_te.values
boot = []
for _ in range(2000):
    idx = rng.integers(0, len(yt), len(yt))
    if yt[idx].min() != yt[idx].max():
        boot.append(roc_auc_score(yt[idx], p_final[idx]))
R["test_auc_ci95"] = [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)]

# ----------------------------------------------------------------------
# 7. IS IT BETTER THAN CHANCE?  Permutation test: shuffle the answers many times, see how often the
#    model still scores as well. A small p-value would mean the model found a real pattern.
# ----------------------------------------------------------------------
score, perm_scores, pval = permutation_test_score(final, X_tr, y_tr, scoring="roc_auc", cv=cv5,
                                                  n_permutations=200, random_state=SEED, n_jobs=-1)
R["permutation"] = {"cv_auc": round(score, 3), "null_mean": round(perm_scores.mean(), 3), "p_value": round(float(pval), 3)}

# ----------------------------------------------------------------------
# 8. SANITY CHECK: can this exact pipeline learn when a real pattern exists?
#    Target = 'earns above the median salary' (known to depend on department and tenure).
#    Salary-based features are removed so the answer is not handed over directly.
# ----------------------------------------------------------------------
ysal = (df.Salary > df.Salary.median()).astype(int)
cols_sal_num, cols_sal_cat = ["TenureYears", "PerformanceRating", "TrainingHours", "AbsenceDays"], ["Department", "Education", "Location"]
pre_s = ColumnTransformer([("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), cols_sal_num),
                           ("cat", OneHotEncoder(handle_unknown="ignore"), cols_sal_cat)])
Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(df[cols_sal_num + cols_sal_cat], ysal, test_size=0.2, stratify=ysal, random_state=SEED)
chk = Pipeline([("pre", pre_s), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]).fit(Xs_tr, ys_tr)
R["sanity_check_auc"] = round(roc_auc_score(ys_te, chk.predict_proba(Xs_te)[:, 1]), 3)

# ----------------------------------------------------------------------
# 9. WHICH FEATURES MATTER? (permutation importance on the test set)
# ----------------------------------------------------------------------
pi = permutation_importance(final, X_te, y_te, scoring="roc_auc", n_repeats=30, random_state=SEED, n_jobs=-1)
imp = pd.DataFrame({"Feature": X_te.columns, "Drop_in_AUC": pi.importances_mean, "Std": pi.importances_std}).sort_values("Drop_in_AUC", ascending=False)
R["importance"] = imp.round(4).to_dict("records")

# Logistic regression coefficients (direction of each effect), shown for the report
lr = fitted["Logistic regression"]
names = lr.named_steps["pre"].get_feature_names_out()
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=[n.split("__")[1] for n in names]).sort_values()
R["lr_coef_top"] = {k: round(v, 3) for k, v in coef.reindex(coef.abs().sort_values(ascending=False).index).head(6).items()}

# ----------------------------------------------------------------------
# 10. SAVE MODEL AND PREDICTIONS
# ----------------------------------------------------------------------
joblib.dump(final, "attrition_model.joblib")
out = X_te.copy()
out["ActualLeft"] = y_te
out["PredictedProbability"] = p_final.round(3)
out["PredictedLeft"] = pred_final
out.to_csv("test_predictions.csv", index=False)

# ----------------------------------------------------------------------
# 11. CHARTS
# ----------------------------------------------------------------------
BLUE, LIGHT, ORANGE, INK, MUTED, GREY = "#2a6f97", "#a9c7dc", "#d9822b", "#1f2933", "#52606D", "#9aa5b1"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bfc7d1", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titleweight": "bold", "axes.titlecolor": INK})


def save(name):
    plt.tight_layout(); plt.savefig(f"charts_w4/{name}.png", dpi=170); plt.close()


# C1 ROC curves
fig, ax = plt.subplots(figsize=(6, 5.2))
styles = {"Logistic regression": (BLUE, "-"), "Decision tree": (ORANGE, "-"), "Random forest": ("#4c9a6a", "-")}
for n, (c, ls) in styles.items():
    fpr, tpr, _ = roc_curve(y_te, probs[n])
    ax.plot(fpr, tpr, color=c, ls=ls, lw=2, label=f"{n} (AUC {roc_auc_score(y_te, probs[n]):.2f})")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1.5, label="Pure guessing (AUC 0.50)")
ax.set_xlabel("False positive rate (stayers wrongly flagged)"); ax.set_ylabel("True positive rate (leavers correctly caught)")
ax.set_title("ROC curves on the test set", loc="left"); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.set_aspect("equal"); save("m1_roc_curves")

# C2 confusion matrix of the final model
fig, ax = plt.subplots(figsize=(5.4, 4.6))
cm = np.array([[tn, fp], [fn, tp]])
ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.25)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=20, fontweight="bold", color="white" if cm[i, j] > cm.max() * .55 else INK)
ax.set_xticks([0, 1], ["Predicted\nstayed", "Predicted\nleft"]); ax.set_yticks([0, 1], ["Actually\nstayed", "Actually\nleft"])
ax.set_title(f"Confusion matrix: {final_name}", loc="left", fontsize=11)
for s in ax.spines.values():
    s.set_visible(False)
save("m2_confusion_matrix")

# C3 cross-validated AUC comparison
fig, ax = plt.subplots(figsize=(7, 3.8))
order = list(cv_scores)
means = [cv_scores[n].mean() for n in order]; sds = [cv_scores[n].std() for n in order]
labels = ["Baseline", "Logistic\nregression", "Decision\ntree", "Random\nforest"]
ax.bar(labels, means, yerr=sds, color=[GREY, BLUE, BLUE, BLUE], width=0.6, capsize=4, error_kw={"ecolor": INK, "lw": 1})
ax.axhline(0.5, color=ORANGE, ls="--", lw=1.5); ax.text(3.45, 0.505, "chance = 0.50", color=ORANGE, fontsize=8.5, ha="right")
for i, v in enumerate(means):
    ax.text(i, v + sds[i] + 0.012, f"{v:.2f}", ha="center", fontsize=9.5, color=INK)
ax.set_ylim(0.3, 0.8); ax.set_ylabel("Cross-validated ROC AUC")
ax.set_title("No model clearly beats guessing", loc="left"); save("m3_model_comparison")

# C4 feature importance
fig, ax = plt.subplots(figsize=(7, 4.2))
top = imp.head(8).iloc[::-1]
ax.barh(top.Feature, top.Drop_in_AUC, xerr=top.Std, color=BLUE, height=0.6, error_kw={"ecolor": INK, "lw": 1}, capsize=3)
ax.axvline(0, color=INK, lw=0.8)
ax.set_xlabel("Drop in test AUC when the feature is shuffled (bigger = more useful)")
ax.set_title("Feature importance is tiny and mixed", loc="left"); save("m4_feature_importance")

# C5 predicted probability by true outcome
fig, ax = plt.subplots(figsize=(7, 3.8))
bins = np.linspace(0, 1, 21)
ax.hist(p_final[yt == 0], bins=bins, alpha=0.75, color=BLUE, label="Actually stayed", density=True)
ax.hist(p_final[yt == 1], bins=bins, alpha=0.65, color=ORANGE, label="Actually left", density=True)
ax.axvline(0.5, color=INK, ls="--", lw=1)
ax.set_xlabel("Model's predicted probability of leaving"); ax.set_ylabel("Share of employees (density)")
ax.set_title("The two groups look almost the same to the model", loc="left"); ax.legend(frameon=False); save("m5_score_distribution")

json.dump(R, open("model_results.json", "w"), indent=1, default=float)
pd.set_option("display.width", 200)
print(met.to_string(index=False)); print()
print(json.dumps({k: R[k] for k in ["n_rows", "n_left", "left_rate_pct", "n_train", "n_test", "left_train", "left_test", "tuning", "cv_auc",
                                    "final_model", "final_params", "confusion", "baseline_accuracy_pct", "test_auc_ci95", "permutation",
                                    "sanity_check_auc", "lr_coef_top"]}, indent=1, default=float))
print(imp.round(4).head(8).to_string(index=False))

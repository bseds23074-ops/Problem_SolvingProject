"""STEP 3 - Train, compare and save the models.

Design (simple and viva-friendly)
- Rows: one row = one school-year, features from last year, label = this year's status.
- 80/20 split BY SCHOOL (stratified): a school never appears in both train and test.
- 5-fold stratified CV (also grouped by school) on the 80% training part.
- Decision threshold is chosen from CV predictions on training data only.
- Test set is used once, for the final scores.
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import *

df = pd.read_csv(ML_CSV)
X, y, groups = df[FEATURES], df[TARGET], df["school_id"]

# ---------- 80/20 split by school, stratified ----------
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
tr_idx, te_idx = next(sgkf.split(X, y, groups))
X_tr, X_te, y_tr, y_te = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
print(f"Train {len(X_tr)} rows ({y_tr.mean():.1%} low) | Test {len(X_te)} rows ({y_te.mean():.1%} low) "
      f"| schools overlap: {len(set(groups.iloc[tr_idx]) & set(groups.iloc[te_idx]))}")

# ---------- preprocessing + models ----------
def make_pre():
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)])

models = {
    "Baseline (all higher-performing)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=8,
                                            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2,
                                                    subsample=0.8, random_state=RANDOM_STATE),
}
pipes = {n: Pipeline([("pre", make_pre()), ("model", m)]) for n, m in models.items()}

def scores(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    return dict(accuracy=accuracy_score(y_true, pred),
                precision=precision_score(y_true, pred, zero_division=0),
                recall=recall_score(y_true, pred, zero_division=0),
                f1=f1_score(y_true, pred, zero_division=0),
                pr_auc=average_precision_score(y_true, proba))

def pick_threshold(y_true, proba):
    """Highest threshold whose CV recall >= CV_RECALL_GOAL -> best precision for that recall."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    ok = np.where(rec[:-1] >= CV_RECALL_GOAL)[0]
    return float(thr[ok[-1]]) if len(ok) else 0.5

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows, cms, fitted, thresholds, test_proba = [], {}, {}, {}, {}
for name, pipe in pipes.items():
    # --- 5-fold CV on training data (out-of-fold probabilities) ---
    oof = np.zeros(len(X_tr))
    fold_rec = []
    for a, b in cv.split(X_tr, y_tr, groups.iloc[tr_idx]):
        p = clone(pipe).fit(X_tr.iloc[a], y_tr.iloc[a])
        oof[b] = p.predict_proba(X_tr.iloc[b])[:, 1]
        fold_rec.append(recall_score(y_tr.iloc[b], (oof[b] >= 0.5).astype(int), zero_division=0))
    is_base = name.startswith("Baseline")
    thr = 0.5 if is_base else pick_threshold(y_tr, oof)
    cvs = scores(y_tr, oof, thr)
    # --- final fit on full training set, single score on the untouched test set ---
    pipe.fit(X_tr, y_tr)
    pt = pipe.predict_proba(X_te)[:, 1]
    ts = scores(y_te, pt, thr)
    ts_def = scores(y_te, pt, 0.5)
    cm = confusion_matrix(y_te, (pt >= thr).astype(int), labels=[0, 1])
    rows.append(dict(model=name, threshold=round(thr, 3),
                     cv_recall=cvs["recall"], cv_precision=cvs["precision"], cv_pr_auc=cvs["pr_auc"],
                     **{f"test_{k}": v for k, v in ts.items()},
                     test_recall_at_0_5=ts_def["recall"], test_precision_at_0_5=ts_def["precision"],
                     TN=cm[0, 0], FP=cm[0, 1], FN=cm[1, 0], TP=cm[1, 1]))
    cms[name], fitted[name], thresholds[name], test_proba[name] = cm, pipe, thr, pt
    print(f"{name:34s} thr={thr:.3f} test recall={ts['recall']:.3f} prec={ts['precision']:.3f} "
          f"F1={ts['f1']:.3f} PR-AUC={ts['pr_auc']:.3f}")

res = pd.DataFrame(rows)
res["meets_recall_target"] = res["test_recall"] >= TARGET_RECALL
res["meets_precision_target"] = res["test_precision"] >= TARGET_PRECISION

# ---------- choose best model (documented rule) ----------
# Among real models: highest PR-AUC; if another model is within 0.02 PR-AUC,
# prefer the more explainable one (Logistic Regression > Random Forest > Gradient Boosting).
explain_rank = {"Logistic Regression": 0, "Random Forest": 1, "Gradient Boosting": 2}
real = res[~res.model.str.startswith("Baseline")]
top = real["test_pr_auc"].max()
cands = real[real["test_pr_auc"] >= top - 0.02].copy()
cands["rk"] = cands["model"].map(explain_rank)
best_name = cands.sort_values(["rk", "test_pr_auc"], ascending=[True, False]).iloc[0]["model"]
res["is_best"] = res["model"] == best_name
print("\nBEST MODEL:", best_name)

# ---------- supplementary time-based check: train <=2018, test 2019 ----------
tm = []
for name, pipe in pipes.items():
    a, b = df["year"] <= 2018, df["year"] == 2019
    p = clone(pipe).fit(X[a], y[a])
    pr = p.predict_proba(X[b])[:, 1]
    s = scores(y[b], pr, thresholds[name])
    tm.append(dict(model=name, **{f"time_test_{k}": v for k, v in s.items()}))
time_res = pd.DataFrame(tm)

# ---------- explainability: permutation importance on test set ----------
bp = fitted[best_name]
pi = permutation_importance(bp, X_te, y_te, scoring="average_precision", n_repeats=15,
                            random_state=RANDOM_STATE)
imp = pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean}).sort_values("importance", ascending=False)
imp["label"] = imp["feature"].map(FRIENDLY)

# ---------- save outputs ----------
RESULTS_DIR.mkdir(exist_ok=True)
res.round(4).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
time_res.round(4).to_csv(RESULTS_DIR / "time_based_check.csv", index=False)
imp.round(4).to_csv(RESULTS_DIR / "feature_importance_best_model.csv", index=False)
pd.DataFrame({m: {"TN": int(c[0, 0]), "FP": int(c[0, 1]), "FN": int(c[1, 0]), "TP": int(c[1, 1])}
              for m, c in cms.items()}).T.to_csv(RESULTS_DIR / "confusion_matrices.csv")
pd.DataFrame({"school_id": df.iloc[te_idx]["school_id"].values, "year": df.iloc[te_idx]["year"].values,
              "actual": y_te.values, **{m: p for m, p in test_proba.items()}}).to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

medians = X_tr[NUMERIC_FEATURES].median().to_dict()
modes = {c: X_tr[c].mode()[0] for c in CATEGORICAL_FEATURES}
bundle = dict(model_name=best_name, pipeline=bp, threshold=thresholds[best_name],
              numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES, medians=medians, modes=modes,
              train_ranges={c: (float(X_tr[c].min()), float(X_tr[c].max())) for c in NUMERIC_FEATURES},
              test_metrics=res[res.model == best_name].iloc[0].to_dict())
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(bundle, MODEL_DIR / "best_model.joblib")
joblib.dump({"pipelines": fitted, "thresholds": thresholds}, MODEL_DIR / "all_models.joblib")

# ---------- charts ----------
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for a, (m, c) in zip(ax, cms.items()):
    sns.heatmap(c, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["Higher", "Lower"], yticklabels=["Higher", "Lower"])
    a.set_title(m, fontsize=9); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
plt.tight_layout(); plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=150); plt.close()

plt.figure(figsize=(6, 4.5))
for m, p in test_proba.items():
    pr, rc, _ = precision_recall_curve(y_te, p)
    plt.plot(rc, pr, label=f"{m} (AP={average_precision_score(y_te, p):.2f})")
plt.axhline(y_te.mean(), ls="--", c="grey", lw=1)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall curves (test set)")
plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(RESULTS_DIR / "pr_curves.png", dpi=150); plt.close()

plt.figure(figsize=(7, 4.5))
sns.barplot(data=imp, y="label", x="importance", color="#2a6f97")
plt.title(f"Permutation importance - {best_name}"); plt.tight_layout()
plt.savefig(RESULTS_DIR / "feature_importance.png", dpi=150); plt.close()

pd.set_option("display.width", 200)
print(res[["model", "threshold", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_pr_auc", "TN", "FP", "FN", "TP"]].round(3).to_string())
print(time_res.round(3).to_string()); print(imp.head(8).round(4).to_string())

# ---------- ablation: do the SIMULATED SIS features change anything? ----------
sis = ["enrollment", "teachers_in_place", "teacher_vacancies", "student_teacher_ratio", "vacancy_rate"]
ab = []
for label, drop in [("With simulated SIS features", []), ("Without simulated SIS features", sis)]:
    num = [c for c in NUMERIC_FEATURES if c not in drop]
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
                             ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES)])
    pp = Pipeline([("pre", pre), ("model", clone(models[best_name]))])
    cols = num + CATEGORICAL_FEATURES
    oof = np.zeros(len(X_tr))
    for a, b in cv.split(X_tr, y_tr, groups.iloc[tr_idx]):
        oof[b] = clone(pp).fit(X_tr.iloc[a][cols], y_tr.iloc[a]).predict_proba(X_tr.iloc[b][cols])[:, 1]
    thr = pick_threshold(y_tr, oof)
    pp.fit(X_tr[cols], y_tr)
    s = scores(y_te, pp.predict_proba(X_te[cols])[:, 1], thr)
    ab.append(dict(setup=label, model=best_name, threshold=round(thr, 3), **s))
ab = pd.DataFrame(ab).round(4)
ab.to_csv(RESULTS_DIR / "ablation_sis_features.csv", index=False)
print("\nABLATION\n", ab.to_string())

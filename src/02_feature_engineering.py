"""STEP 2 - Simulated SIS columns + leakage-safe features.

SIS (sis.pesrp.edu.pk) could not be accessed for school-level data, so enrollment,
teachers, vacancies and student-teacher ratio are SIMULATED (flag: sis_data_source).
They are generated WITHOUT looking at pass % or the target, so they never leak it
(and, honestly, carry no real information about performance).

Leakage rule: to predict year t we only use information from years < t
(plus simulated SIS columns). Same-year results are never used as features.
"""
import numpy as np
import pandas as pd
from config import *

rng = np.random.default_rng(RANDOM_STATE)
df = pd.read_csv(CLEAN_CSV).sort_values(["school_id", "year"]).reset_index(drop=True)

# ---------------- 1. Simulated SIS indicators ----------------
# Each school gets a stable "base" student-teacher ratio (girls' schools a bit lower),
# plus small yearly noise. Enrollment is tied to the size of the exam cohort (appeared),
# because a school with many Class-10 candidates has a bigger school. NOT to pass %.
ids = df["school_id"].unique()
base_ratio = {}
for sid in ids:
    g = df.loc[df.school_id == sid, "gender"].iloc[0]
    mu = 34 if g == "Girls" else 40
    base_ratio[sid] = np.clip(rng.normal(mu, 8), 18, 65)
base_vac = {sid: np.clip(rng.normal(0.12, 0.07), 0, 0.40) for sid in ids}

enr = (df["appeared"] * rng.uniform(3.0, 5.0, len(df)) + rng.normal(40, 25, len(df))).round()
df["enrollment"] = np.maximum(enr, df["appeared"] + 30).astype(int)
ratio = df["school_id"].map(base_ratio) * rng.normal(1, 0.04, len(df))
df["teachers_in_place"] = np.maximum((df["enrollment"] / ratio).round(), 4).astype(int)
vac_rate = df["school_id"].map(base_vac)
df["teacher_vacancies"] = rng.binomial(
    (df["teachers_in_place"] * 0.6 + 3).astype(int), np.clip(vac_rate, 0.02, 0.4)
)
df["sanctioned_posts"] = df["teachers_in_place"] + df["teacher_vacancies"]
df["student_teacher_ratio"] = (df["enrollment"] / df["teachers_in_place"]).round(1)
df["vacancy_rate"] = (df["teacher_vacancies"] / df["sanctioned_posts"] * 100).round(1)
df["sis_data_source"] = "SIMULATED"

# ---------------- 2. History features (years < t only) ----------------
g = df.groupby("school_id")
df["prev_year"] = g["year"].shift(1)
consecutive = df["prev_year"] == df["year"] - 1          # only trust true previous year
for new, old in [("prev_pass_pct", "pass_pct"), ("prev_pct_A_plus_A", "pct_A_plus_A"),
                 ("prev_appeared", "appeared"), ("prev_low", TARGET)]:
    df[new] = g[old].shift(1).where(consecutive)
# percentile rank of the school among all schools in the previous year (removes yearly grading shifts)
rank = df.groupby("year")["pass_pct"].rank(pct=True) * 100
df["_rank"] = rank
df["prev_rank_pct"] = df.groupby("school_id")["_rank"].shift(1).where(consecutive)
df["hist_mean_pass"] = g["pass_pct"].transform(lambda s: s.shift(1).expanding().mean())
df["n_prior_years"] = g.cumcount()
df["trend"] = (g["pass_pct"].shift(1) - g["pass_pct"].shift(2)).fillna(0)
df.drop(columns=["_rank"], inplace=True)
df.to_csv(ROOT / "data" / "processed" / "combined_dataset.csv", index=False)

# ---------------- 3. ML table: rows that have last year's result ----------------
ml = df[df["prev_pass_pct"].notna()].copy()
cols = ["school_id", "school_name", "year"] + FEATURES + [TARGET]
ml[cols].to_csv(ML_CSV, index=False)

# ---------------- 4. Profiles for predicting NEXT year (2020) ----------------
last = df[df["year"] == df["year"].max()].copy()
nxt = pd.DataFrame({
    "school_id": last["school_id"], "school_name": last["school_name"],
    "predict_year": last["year"] + 1,
    "prev_pass_pct": last["pass_pct"], "prev_pct_A_plus_A": last["pct_A_plus_A"],
    "prev_appeared": last["appeared"], "prev_rank_pct": last["_rank"] if "_rank" in last else np.nan,
})
last = last.assign(_r=df.groupby("year")["pass_pct"].rank(pct=True).loc[last.index] * 100)
nxt["prev_rank_pct"] = last["_r"]
nxt["prev_low"] = last[TARGET]
allpast = df.groupby("school_id")["pass_pct"].mean()
nxt["hist_mean_pass"] = last["school_id"].map(allpast)
nxt["trend"] = (last["pass_pct"] - df.groupby("school_id")["pass_pct"].shift(1).loc[last.index]).fillna(0)
nxt["n_prior_years"] = last["n_prior_years"] + 1
for c in ["enrollment", "teachers_in_place", "teacher_vacancies", "student_teacher_ratio", "vacancy_rate", "gender", "tehsil"]:
    nxt[c] = last[c]
nxt.to_csv(NEXT_CSV, index=False)

print("Combined:", df.shape, "| ML rows:", ml.shape, "| next-year profiles:", nxt.shape)
print("ML target share:", round(ml[TARGET].mean(), 3))
print(ml[FEATURES].describe().T[["mean", "min", "max"]].round(2))
print("Corr(sim ratio, pass_pct) =", round(df[["student_teacher_ratio", "pass_pct"]].corr().iloc[0, 1], 3))

"""Shared settings. Keep every constant here so the whole project stays consistent."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "lahore_public_high_schools_ssc_2015_2019.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "clean_schools.csv"
ML_CSV = ROOT / "data" / "processed" / "ml_dataset.csv"
NEXT_CSV = ROOT / "data" / "processed" / "next_year_profiles.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42

# ---- Target definition -------------------------------------------------
# A school is LOWER-performing (1) in a year if its SSC pass % is in the
# bottom 25% of all Lahore public high schools that year. Otherwise 0.
LOW_QUANTILE = 0.25

# ---- Targets from the proposal ----------------------------------------
TARGET_RECALL = 0.75
TARGET_PRECISION = 0.40
# Threshold tuning uses a safety margin above the recall target
CV_RECALL_GOAL = 0.80

NUMERIC_FEATURES = [
    "prev_pass_pct", "prev_pct_A_plus_A", "prev_appeared", "prev_rank_pct",
    "prev_low", "hist_mean_pass", "trend", "n_prior_years",
    "enrollment", "teachers_in_place", "teacher_vacancies",
    "student_teacher_ratio", "vacancy_rate",
]
CATEGORICAL_FEATURES = ["gender", "tehsil"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "low_performing"

FRIENDLY = {
    "prev_pass_pct": "Last year's pass %",
    "prev_pct_A_plus_A": "Last year's A+/A share %",
    "prev_appeared": "Last year's candidates",
    "prev_rank_pct": "Last year's rank (0=worst,100=best)",
    "prev_low": "Was lower-performing last year",
    "hist_mean_pass": "Average pass % of all past years",
    "trend": "Pass % change (last yr vs year before)",
    "n_prior_years": "Years of past results",
    "enrollment": "Enrollment (simulated)",
    "teachers_in_place": "Teachers in place (simulated)",
    "teacher_vacancies": "Teacher vacancies (simulated)",
    "student_teacher_ratio": "Student-teacher ratio (simulated)",
    "vacancy_rate": "Vacancy rate % (simulated)",
    "gender": "School gender", "tehsil": "Tehsil",
}

---
title: "Lahore School Performance Prediction - Identifying Schools That Need Educational Support"
subtitle: "Project report and viva notes | Zuwayr Irfan (Bseds23046), Ahmed Hassan (Bseds23074)"
---

# 1. Problem in one paragraph
Education officers cannot visit every school. We build a simple model that uses a school's **last year's results** and school indicators to predict whether it will be **lower-performing** this year. Flagged schools get a review. Missing a weak school costs more than flagging a good one, so we aim for **recall >= 0.75** with **precision >= 0.40**.

# 2. Data and sources
| Source | What we used | Status |
|---|---|---|
| Project CSV (SSC 2015-2019) | 1,742 school-year rows, 418 Lahore public high schools: pass %, grades, tehsil, gender | Real, kept unchanged |
| Punjab SIS (sis.pesrp.edu.pk) | Enrollment, teachers, vacancies | **Not accessible** for school-level download, so not collected |
| Simulated SIS columns | enrollment, teachers_in_place, teacher_vacancies, sanctioned_posts, student_teacher_ratio, vacancy_rate | **SIMULATED** (flag `sis_data_source`) |
| Enrollment rate | - | Not created: needs a catchment-population denominator we do not have |

## How the simulated columns were made (fixed random seed 42)
- Each school gets a stable base student-teacher ratio (mean 34 for girls, 40 for boys, SD 8) and a base vacancy rate (mean 12%).
- Enrollment = candidates that appeared x random factor (3 to 5) + noise.
- Teachers = enrollment / ratio. Vacancies = random draw from the school's vacancy rate.
- **Not linked to pass % or to the label**, so they cannot leak the answer. The price is that they carry **no real information** (see section 6).

# 3. Data preparation
| Step | Result |
|---|---|
| Inspect | 1,742 rows x 27 columns; 4 SIS columns fully empty; 418 empty `prev_year_pass_pct` (first year of a school) |
| Duplicates | 0 full duplicates, 0 repeated school-year pairs |
| Names/categories | Spaces and case cleaned; MALE/FEMALE/BOTH -> Boys/Girls/Co-education; tehsil title case |
| Checks | passed <= appeared always; pass_pct = passed / appeared (all rows) |
| Missing values | Previous-year features exist only if the school has the previous year (1,311 usable rows). Missing numbers are median-filled inside the model pipeline |
| Encoding / scaling | One-hot for gender and tehsil; StandardScaler for numbers (needed by Logistic Regression) |

# 4. Target variable
- **1 = Lower-performing**: pass % is in the **bottom 25%** of all Lahore public high schools **in the same year**.
- **0 = Higher-performing**: everyone else.
- Why a yearly percentile: grading difficulty changes by year (average pass % moved between 74.6 and 79.3), so a fixed cutoff would flag whole years.
- Verified: our recomputed rule matches the CSV column `low_performing` for 99.7% of rows (5 rows differ at tie boundaries). Share of label 1 is 25% in every year.
- The same threshold is used in every script and in the dashboard.

# 5. Avoiding leakage
- Features for year t use **only years before t**: last year's pass %, A+/A share, candidates, rank, whether it was low, average of all past years, and trend.
- **No same-year result** (pass %, grades) is a feature.
- The split is **by school**: a school is either in training or in testing, never both. Otherwise the model could recognise a school from its other years.
- The decision threshold is chosen from cross-validation on training data only. The test set is used once.
- Extra check: train on 2016-2018, test on 2019 (section 6).

# 6. Results (20% unseen test schools: 261 rows, 66 lower-performing)
| Model | Accuracy | Precision | Recall | F1 | PR-AUC | Missed (FN) | False flags (FP) |
|---|---|---|---|---|---|---|---|
| Baseline (all higher) | 0.747 | 0.000 | 0.000 | 0.000 | 0.253 | 66 | 0 |
| **Logistic Regression** | **0.812** | **0.588** | **0.864** | **0.699** | 0.718 | 9 | 40 |
| Random Forest | 0.801 | 0.569 | 0.879 | 0.691 | 0.668 | 8 | 44 |
| Gradient Boosting | 0.797 | 0.564 | 0.864 | 0.683 | 0.729 | 9 | 44 |

- **Targets met:** recall >= 0.75 and precision >= 0.40 for all three real models.
- **5-fold CV (training only):** recall about 0.80 and precision about 0.48-0.50 for all three, PR-AUC about 0.59. CV precision is lower than test precision, so the test numbers are a bit lucky. Quote both in the viva.
- **Threshold:** the highest cut-off that keeps CV recall at 0.80 or more (a safety margin above 0.75). Logistic Regression: 0.494.
- **Time-based check (train 2016-2018, test 2019):** precision 0.53-0.56, recall 0.81-0.86. Still meets targets.
- **Best model: Logistic Regression.** Gradient Boosting has a slightly higher PR-AUC (0.729 vs 0.718), but the gap is under 0.02, so we choose the most explainable model.
- **Why all models look alike:** the signal is simple. Last year's performance and school gender explain most of it; there is little for complex models to add.

## What drives predictions
- **School gender is the strongest signal:** boys' schools are 46% lower-performing, girls' schools 8% (2015-2019).
- Last year's candidates, A+/A share, rank, trend and pass % also matter.
- **Ablation:** removing all simulated SIS columns gives recall 0.864, precision 0.600, PR-AUC 0.713 (with them: 0.864, 0.588, 0.718). **The simulated columns add nothing**, as expected for dummy data. Any importance they show is noise.

## Limits (be honest in the viva)
- Simulated SIS data means we cannot claim that teachers, vacancies or ratio affect results. Real SIS data is the next step.
- Gender is a strong predictor. It is a fact about this data, not a reason to treat schools unfairly; flagged schools should get support, not blame.
- Only 5 years. 2 of 418 schools are co-education. All schools are level "High".
- 40 false flags out of 261 rows means some unnecessary reviews. This is the accepted cost of high recall.
- The model needs a school's previous-year result, so brand-new schools cannot be scored.

# 7. Dashboard (Streamlit)
- **Overview:** total schools, lower/higher counts, average pass %, student-teacher ratio, enrollment, teachers.
- **Performance Analysis:** school-wise ranking, boys vs girls, tehsil, enrollment, teachers, vacancies, ratio (simulated charts carry a SIMULATED badge).
- **ML Results:** four-model comparison, confusion matrices, PR curves, PR-AUC, best model, target check.
- **Prediction Tool:** choose a school or type a hypothetical one; shows probability, decision, top contributing indicators, recommendation ("Priority for Educational Review" / "Regular Monitoring").
- **Priority List:** all schools ranked by predicted risk for 2020, downloadable.
- **Filters:** school name, tehsil, gender, level, performance category, year.
- The dashboard loads `models/best_model.joblib`. No retraining.
- How contributions are computed: each indicator is replaced by a typical (median) value; the change in predicted risk is its effect.

# 8. Viva quick answers
| Question | Short answer |
|---|---|
| What is the target? | 1 if the school's pass % is in the bottom 25% that year |
| Why recall first? | Missing a weak school costs more than an extra review |
| Why is there no leakage? | Features come from earlier years; split is by school |
| Why Logistic Regression? | Similar scores to the others, easiest to explain |
| Why do all models score alike? | Strong, simple signal (last result + gender) |
| Is SIS data real? | No. Simulated and labelled. It did not change results |
| Did you hit the targets? | Yes on the test set: recall 0.86, precision 0.59. In CV precision was about 0.48 |
| Why not accuracy? | 75% of schools are higher-performing; predicting all "higher" already gives 0.75 accuracy |
| What next? | Get real SIS data, add more years, test on a future year |

# 9. Notes on the supplied files
- The presentation mentions BISE gazette results for 2025-2026. This project uses the supplied CSV (SSC 2015-2019) as instructed. Update the slides to match, or swap in the gazette data later; the scripts need only the same column names.
- The brief's deliverables list was cut off after "Original dataset". We also made the cleaned/combined data, ML dataset, data dictionary, model results and predictions in the workbook.

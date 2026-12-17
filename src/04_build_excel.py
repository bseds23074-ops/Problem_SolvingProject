"""STEP 4 - Build the formatted Excel workbook."""
import joblib
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from config import *

raw = pd.read_csv(RAW_CSV)
comb = pd.read_csv(ROOT / "data" / "processed" / "combined_dataset.csv")
ml = pd.read_csv(ML_CSV)
res = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
imp = pd.read_csv(RESULTS_DIR / "feature_importance_best_model.csv")
tm = pd.read_csv(RESULTS_DIR / "time_based_check.csv")
ab = pd.read_csv(RESULTS_DIR / "ablation_sis_features.csv")
b = joblib.load(MODEL_DIR / "best_model.joblib")
nxt = pd.read_csv(NEXT_CSV)
nxt["risk_probability"] = b["pipeline"].predict_proba(nxt[FEATURES])[:, 1].round(3)
nxt["recommendation"] = nxt["risk_probability"].ge(b["threshold"]).map({True: "Priority for Educational Review", False: "Regular Monitoring"})
nxt = nxt.sort_values("risk_probability", ascending=False)

readme = pd.DataFrame({"Item": [
    "Project", "Original data", "SIS data", "Simulated columns", "Target (1 = lower-performing)", "Leakage control",
    "Sheets", "Best model", "Honest note"], "Description": [
    "Lahore School Performance Prediction - identifying schools that need educational support (Zuwayr Irfan, Ahmed Hassan).",
    "1,742 school-year records, SSC 2015-2019, 418 Lahore public high schools (sheet 1_Original_Data, unchanged).",
    "Punjab SIS (sis.pesrp.edu.pk) school-level data could not be accessed, so SIS indicators were NOT collected.",
    "enrollment, teachers_in_place, teacher_vacancies, sanctioned_posts, student_teacher_ratio, vacancy_rate are SIMULATED (orange headers, sis_data_source = SIMULATED). They are not government records.",
    "pass_pct in the bottom 25% of all schools in the same year. Verified: matches the original column for 99.7% of rows.",
    "To predict year t, only results from earlier years are used. Same-year results are never features.",
    "1_Original_Data | 2_Cleaned_Combined | 3_ML_Dataset | 4_Data_Dictionary | 5_Model_Results | 6_Next_Year_Predictions",
    f"{b['model_name']} (threshold {b['threshold']:.3f}).",
    "Simulated SIS features carry no real signal (see ablation in 5_Model_Results). Real predictive power comes from last year's results and school gender."]})

dd = pd.DataFrame([
 ("school_id","Original","Unique school code"),("school_name","Cleaned","School name (spaces/case cleaned)"),
 ("board / district / level","Original","Examination board, district, school level"),("tehsil","Cleaned","Lahore City or Lahore Cantt"),
 ("gender","Cleaned","Boys / Girls / Co-education (from MALE / FEMALE / BOTH)"),("year","Original","SSC exam year"),
 ("appeared, passed","Original","Candidates who appeared / passed"),("A+ ... F","Original","Number of candidates per grade"),
 ("pass_pct","Original","passed / appeared x 100"),("pct_A_plus_A","Original","Share of A+ and A grades (%)"),
 ("low_performing","Original (verified)","TARGET: 1 if pass_pct is in the bottom 25% that year, else 0"),
 ("low_below_70, low_below_55","Original","Alternative fixed-threshold labels (not used)"),
 ("enrollment","SIMULATED","Total school enrollment, tied to exam cohort size, not to pass %"),
 ("teachers_in_place","SIMULATED","Teachers = enrollment / school's base ratio"),
 ("teacher_vacancies","SIMULATED","Binomial draw using a per-school vacancy rate"),
 ("sanctioned_posts","SIMULATED","teachers_in_place + teacher_vacancies"),
 ("student_teacher_ratio","SIMULATED","enrollment / teachers_in_place"),
 ("vacancy_rate","SIMULATED","vacancies / sanctioned posts x 100"),
 ("prev_pass_pct","Feature","Pass % in the previous year"),("prev_pct_A_plus_A","Feature","A+/A share, previous year"),
 ("prev_appeared","Feature","Candidates, previous year"),("prev_rank_pct","Feature","Percentile rank among schools, previous year (0 worst, 100 best)"),
 ("prev_low","Feature","Was lower-performing in previous year"),("hist_mean_pass","Feature","Mean pass % of all earlier years"),
 ("trend","Feature","Pass % last year minus year before (0 if unavailable)"),("n_prior_years","Feature","Number of earlier years on record"),
], columns=["Column", "Source", "Meaning"])

path = ROOT / "Lahore_School_Performance_Dataset.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as w:
    readme.to_excel(w, "README", index=False)
    raw.to_excel(w, "1_Original_Data", index=False)
    comb.to_excel(w, "2_Cleaned_Combined", index=False)
    ml.to_excel(w, "3_ML_Dataset", index=False)
    dd.to_excel(w, "4_Data_Dictionary", index=False)
    r = 0
    for title, t in [("Model comparison (test = 20% unseen schools, CV = 5-fold on training)", res.round(3)),
                     ("Permutation importance, best model", imp.round(4)),
                     ("Time-based check: train 2016-2018, test 2019", tm.round(3)),
                     ("Ablation: effect of simulated SIS features", ab.round(3))]:
        pd.DataFrame([[title]]).to_excel(w, "5_Model_Results", startrow=r, index=False, header=False)
        t.to_excel(w, "5_Model_Results", startrow=r + 1, index=False); r += len(t) + 4
    nxt.round(3).to_excel(w, "6_Next_Year_Predictions", index=False)

wb = load_workbook(path)
head = PatternFill("solid", fgColor="1D4E89"); sim = PatternFill("solid", fgColor="E09F3E")
sim_cols = {"enrollment", "teachers_in_place", "teacher_vacancies", "sanctioned_posts", "student_teacher_ratio", "vacancy_rate", "sis_data_source"}
for ws in wb:
    hdr_rows = [1]
    if ws.title == "5_Model_Results":
        hdr_rows = [c.row + 1 for c in ws["A"] if isinstance(c.value, str) and c.value[:5] in ("Model", "Perm", "Time-", "Ablat")]
        for c in ws["A"]:
            if c.row in [h - 1 for h in hdr_rows]: c.font = Font(bold=True, size=12, color="1D4E89")
    for hr in hdr_rows:
        for c in ws[hr]:
            if c.value is None: continue
            c.fill = sim if (c.value in sim_cols) else head
            c.font = Font(bold=True, color="FFFFFF"); c.alignment = Alignment(wrap_text=True, vertical="center")
    for i, col in enumerate(ws.columns, 1):
        m = max((len(str(c.value)) for c in col[:300] if c.value is not None), default=8)
        ws.column_dimensions[get_column_letter(i)].width = min(max(10, m + 2), 70 if ws.title in ("README", "4_Data_Dictionary") else 38)
    if ws.title in ("README", "4_Data_Dictionary"):
        for row in ws.iter_rows(min_row=2):
            for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    elif ws.title != "5_Model_Results":
        ws.freeze_panes = "C2"; ws.auto_filter.ref = ws.dimensions
wb["README"].sheet_properties.tabColor = "1D4E89"
wb["2_Cleaned_Combined"].sheet_properties.tabColor = "E09F3E"
wb.save(path); print("saved", path)

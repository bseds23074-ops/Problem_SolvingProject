"""Lahore School Performance Monitor - Streamlit dashboard.
Run:  streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import *  # noqa

st.set_page_config(page_title="Lahore School Performance Monitor", page_icon="🏫", layout="wide")

RED, TEAL, NAVY, GREY = "#c8553d", "#2a9d8f", "#1d4e89", "#8896a6"
CAT_COLORS = {"Lower-performing": RED, "Higher-performing": TEAL}

st.markdown(f"""
<style>
.block-container {{padding-top: 1.2rem; max-width: 1300px;}}
.hero {{background: linear-gradient(120deg,{NAVY},#2c7da0); padding: 20px 26px; border-radius: 14px; color: white; margin-bottom: 14px;}}
.hero h1 {{margin:0; font-size: 1.7rem; color:white;}} .hero p {{margin:4px 0 0; opacity:.9; font-size:.95rem;}}
.kpi {{background:white; border-radius:12px; padding:14px 16px; border-left:5px solid {NAVY}; box-shadow:0 1px 4px rgba(20,40,70,.08); margin-bottom:8px;}}
.kpi .l {{font-size:.75rem; color:#5b6b7c; text-transform:uppercase; letter-spacing:.04em;}}
.kpi .v {{font-size:1.6rem; font-weight:700; color:#16324f;}}
.kpi.red {{border-left-color:{RED};}} .kpi.teal {{border-left-color:{TEAL};}}
.badge {{display:inline-block; background:#fff3cd; color:#7a5b00; border:1px solid #ecd58a; border-radius:20px; padding:2px 10px; font-size:.72rem; font-weight:600;}}
.rec {{border-radius:12px; padding:16px 20px; color:white; font-size:1.25rem; font-weight:700;}}
.rec small {{display:block; font-weight:400; font-size:.9rem; opacity:.95; margin-top:4px;}}
</style>""", unsafe_allow_html=True)


def kpi(label, value, cls=""):
    st.markdown(f'<div class="kpi {cls}"><div class="l">{label}</div><div class="v">{value}</div></div>', unsafe_allow_html=True)


SIM = '<span class="badge">SIMULATED DATA</span>'

# ------------------------------------------------------------------ data
@st.cache_data
def load_data():
    d = pd.read_csv(ROOT / "data" / "processed" / "combined_dataset.csv")
    d["category"] = np.where(d[TARGET] == 1, "Lower-performing", "Higher-performing")
    return d


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_DIR / "best_model.joblib")


@st.cache_data
def load_results():
    r = {k: pd.read_csv(RESULTS_DIR / f) for k, f in
         dict(comp="model_comparison.csv", time="time_based_check.csv",
              imp="feature_importance_best_model.csv", cm="confusion_matrices.csv").items()}
    return r


@st.cache_data
def load_profiles():
    p = pd.read_csv(NEXT_CSV)
    d = load_data()
    p["level"] = p["school_id"].map(d.drop_duplicates("school_id").set_index("school_id")["level"])
    b = load_bundle()
    p["risk_probability"] = b["pipeline"].predict_proba(p[FEATURES])[:, 1]
    p["predicted_category"] = np.where(p["risk_probability"] >= b["threshold"], "Lower-performing", "Higher-performing")
    p["recommendation"] = np.where(p["predicted_category"] == "Lower-performing", "Priority for Educational Review", "Regular Monitoring")
    return p


df, bundle, res, prof = load_data(), load_bundle(), load_results(), load_profiles()
pipe, THR = bundle["pipeline"], bundle["threshold"]


def contributions(row: pd.DataFrame):
    """Model-agnostic 'what-if' explanation: replace one feature at a time with the
    typical (median / most common) value and see how the risk changes."""
    base = pipe.predict_proba(row[FEATURES])[0, 1]
    out = []
    for f in FEATURES:
        r2 = row[FEATURES].copy()
        r2[f] = bundle["medians"][f] if f in bundle["medians"] else bundle["modes"][f]
        out.append((FRIENDLY[f], base - pipe.predict_proba(r2)[0, 1], row[f].iloc[0]))
    return base, pd.DataFrame(out, columns=["Indicator", "Effect on risk", "Value"])


# ------------------------------------------------------------------ sidebar filters
st.sidebar.markdown("## 🔎 Filters")
years = sorted(df["year"].unique())
year_sel = st.sidebar.selectbox("Exam year", ["All years"] + years[::-1], index=1)
names = st.sidebar.multiselect("School name", sorted(df["school_name"].unique()), placeholder="All schools")
tehsil_sel = st.sidebar.multiselect("Tehsil", sorted(df["tehsil"].unique()), default=sorted(df["tehsil"].unique()))
gender_sel = st.sidebar.multiselect("School gender", sorted(df["gender"].unique()), default=sorted(df["gender"].unique()))
level_sel = st.sidebar.multiselect("School level", sorted(df["level"].unique()), default=sorted(df["level"].unique()))
cat_sel = st.sidebar.multiselect("Performance category", list(CAT_COLORS), default=list(CAT_COLORS),
                                 help="Historical tabs: actual result. Priority List: predicted category.")
st.sidebar.caption("Lower-performing = pass % in the bottom 25% of all Lahore public high schools that year.")


def apply(d, cat_col):
    m = d["tehsil"].isin(tehsil_sel) & d["gender"].isin(gender_sel) & d["level"].isin(level_sel) & d[cat_col].isin(cat_sel)
    if names:
        m &= d["school_name"].isin(names)
    return d[m]


f = apply(df, "category")
if year_sel != "All years":
    f = f[f["year"] == year_sel]

st.markdown(f"""<div class="hero"><h1>🏫 Lahore School Performance Monitor</h1>
<p>Early-warning tool for education officers: which public high schools may need support next? &nbsp;|&nbsp; SSC results 2015–2019</p></div>""", unsafe_allow_html=True)
if f.empty:
    st.warning("No schools match the current filters. Please widen the filters in the sidebar.")
    st.stop()

t1, t2, t3, t4, t5 = st.tabs(["📊 Overview", "🔍 Performance Analysis", "🤖 ML Results", "🎯 Prediction Tool", "📋 Priority List"])

# ================================================================== A. OVERVIEW
with t1:
    lab = "school-year records" if year_sel == "All years" else f"schools ({year_sel})"
    st.caption(f"Showing {len(f):,} {lab}. Enrollment, teacher and ratio figures are **simulated** (SIS data was not accessible).")
    c = st.columns(4)
    with c[0]: kpi("Total schools", f"{f['school_id'].nunique():,}")
    with c[1]: kpi("Lower-performing", f"{(f[TARGET]==1).sum():,}", "red")
    with c[2]: kpi("Higher-performing", f"{(f[TARGET]==0).sum():,}", "teal")
    with c[3]: kpi("Average pass %", f"{f['pass_pct'].mean():.1f}%")
    c = st.columns(4)
    with c[0]: kpi("Avg student-teacher ratio (sim.)", f"{f['student_teacher_ratio'].mean():.1f}")
    with c[1]: kpi("Total enrollment (sim.)", f"{f['enrollment'].sum():,.0f}")
    with c[2]: kpi("Total teachers (sim.)", f"{f['teachers_in_place'].sum():,.0f}")
    with c[3]: kpi("Total vacancies (sim.)", f"{f['teacher_vacancies'].sum():,.0f}")
    a, b = st.columns(2)
    with a:
        trend = apply(df, "category").groupby("year").agg(avg_pass=("pass_pct", "mean"), low=(TARGET, "mean")).reset_index()
        fig = px.line(trend, x="year", y="avg_pass", markers=True, title="Average pass % by year", color_discrete_sequence=[NAVY])
        fig.update_layout(yaxis_title="Pass %", xaxis=dict(dtick=1), height=340)
        st.plotly_chart(fig, width="stretch")
    with b:
        cnt = f["category"].value_counts().reset_index()
        fig = px.pie(cnt, names="category", values="count", hole=.55, color="category", color_discrete_map=CAT_COLORS,
                     title="Lower vs higher performing")
        fig.update_layout(height=340)
        st.plotly_chart(fig, width="stretch")
    fig = px.histogram(f, x="pass_pct", color="category", nbins=30, color_discrete_map=CAT_COLORS,
                       title="Distribution of school pass %", barmode="overlay", opacity=.8)
    fig.update_layout(xaxis_title="SSC pass %", height=320)
    st.plotly_chart(fig, width="stretch")

# ================================================================== B. ANALYSIS
with t2:
    st.markdown("#### School-wise performance")
    n = st.slider("Schools to show", 5, 30, 12)
    ranked = f.sort_values("pass_pct")
    a, b = st.columns(2)
    with a:
        fig = px.bar(ranked.head(n), x="pass_pct", y="school_name", orientation="h", color_discrete_sequence=[RED],
                     title=f"Lowest {n} by pass %", hover_data=["year", "appeared"])
        fig.update_layout(yaxis=dict(autorange="reversed", title=""), xaxis_title="Pass %", height=120 + 26 * n)
        st.plotly_chart(fig, width="stretch")
    with b:
        fig = px.bar(ranked.tail(n).iloc[::-1], x="pass_pct", y="school_name", orientation="h", color_discrete_sequence=[TEAL],
                     title=f"Highest {n} by pass %", hover_data=["year", "appeared"])
        fig.update_layout(yaxis=dict(autorange="reversed", title=""), xaxis_title="Pass %", height=120 + 26 * n)
        st.plotly_chart(fig, width="stretch")
    with st.expander("Searchable school table"):
        show = f[["school_name", "year", "tehsil", "gender", "level", "appeared", "pass_pct", "pct_A_plus_A", "category"]]
        st.dataframe(show.sort_values("pass_pct"), width="stretch", hide_index=True)

    st.markdown("#### Boys vs girls schools and tehsils")
    a, b = st.columns(2)
    g = f.groupby("gender").agg(Schools=("school_id", "nunique"), avg_pass=("pass_pct", "mean"), pct_low=(TARGET, "mean")).reset_index()
    g["pct_low"] *= 100
    with a:
        fig = px.bar(g, x="gender", y="avg_pass", text=g["avg_pass"].round(1), color="gender", title="Average pass % by school gender",
                     color_discrete_sequence=[NAVY, "#e09f3e", GREY])
        fig.update_layout(showlegend=False, yaxis_title="Pass %", xaxis_title="", height=340)
        st.plotly_chart(fig, width="stretch")
    with b:
        fig = px.bar(g, x="gender", y="pct_low", text=g["pct_low"].round(1), title="% of records that are lower-performing",
                     color_discrete_sequence=[RED])
        fig.update_layout(yaxis_title="% lower-performing", xaxis_title="", height=340)
        st.plotly_chart(fig, width="stretch")
    tt = f.groupby("tehsil").agg(Schools=("school_id", "nunique"), avg_pass=("pass_pct", "mean"), pct_low=(TARGET, "mean")).reset_index()
    tt["pct_low"] = (tt["pct_low"] * 100).round(1); tt["avg_pass"] = tt["avg_pass"].round(1)
    a, b = st.columns([1, 1])
    with a:
        fig = px.bar(tt, x="tehsil", y="avg_pass", text="avg_pass", title="Tehsil-wise average pass %", color_discrete_sequence=[NAVY])
        fig.update_layout(height=320, xaxis_title="", yaxis_title="Pass %"); st.plotly_chart(fig, width="stretch")
    with b:
        st.markdown("**Tehsil summary**"); st.dataframe(tt, hide_index=True, width="stretch")

    st.markdown(f"#### Enrollment, teachers, vacancies and student-teacher ratio &nbsp; {SIM}", unsafe_allow_html=True)
    st.caption("These indicators are simulated by the project team (see docs). They illustrate the dashboard; they are not government records.")
    a, b = st.columns(2)
    with a:
        fig = px.box(f, x="category", y="enrollment", color="category", color_discrete_map=CAT_COLORS, title="Enrollment by performance category")
        fig.update_layout(showlegend=False, height=330, xaxis_title=""); st.plotly_chart(fig, width="stretch")
    with b:
        fig = px.scatter(f, x="enrollment", y="teachers_in_place", color="category", color_discrete_map=CAT_COLORS,
                         hover_name="school_name", title="Teacher availability vs enrollment", opacity=.7)
        fig.update_layout(height=330, yaxis_title="Teachers in place"); st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    with a:
        fig = px.histogram(f, x="student_teacher_ratio", color="category", color_discrete_map=CAT_COLORS, nbins=30, barmode="overlay",
                           opacity=.8, title="Student-teacher ratio")
        fig.update_layout(height=330); st.plotly_chart(fig, width="stretch")
    with b:
        v = f.groupby("category")[["teacher_vacancies", "vacancy_rate"]].mean().round(2).reset_index()
        fig = px.bar(v, x="category", y="vacancy_rate", color="category", color_discrete_map=CAT_COLORS, text="vacancy_rate",
                     title="Average teacher vacancy rate (%)")
        fig.update_layout(showlegend=False, height=330, xaxis_title=""); st.plotly_chart(fig, width="stretch")
    st.markdown("**Schools with the highest vacancy rates (simulated)**")
    st.dataframe(f.sort_values("vacancy_rate", ascending=False)[["school_name", "year", "teachers_in_place", "teacher_vacancies",
                 "vacancy_rate", "student_teacher_ratio", "category"]].head(15), hide_index=True, width="stretch")

# ================================================================== C. ML RESULTS
with t3:
    comp = res["comp"]
    best = bundle["model_name"]
    st.success(f"🏆 Best model: **{best}** — chosen by highest PR-AUC on the test set; if models are within 0.02, the most explainable one wins.")
    bm = comp[comp["model"] == best].iloc[0]
    c = st.columns(5)
    for col, (lbl, key) in zip(c, [("Recall", "test_recall"), ("Precision", "test_precision"), ("F1-score", "test_f1"),
                                    ("Accuracy", "test_accuracy"), ("PR-AUC", "test_pr_auc")]):
        with col: kpi(lbl + " (test)", f"{bm[key]:.3f}", "teal")
    ok_r, ok_p = bm["test_recall"] >= TARGET_RECALL, bm["test_precision"] >= TARGET_PRECISION
    st.info(f"Project targets: recall ≥ {TARGET_RECALL} → {'✅ met' if ok_r else '❌ not met'} ({bm['test_recall']:.2f}); "
            f"precision ≥ {TARGET_PRECISION} → {'✅ met' if ok_p else '❌ not met'} ({bm['test_precision']:.2f}).")
    tbl = comp[["model", "threshold", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_pr_auc",
                "cv_recall", "cv_precision", "cv_pr_auc"]].copy()
    tbl.columns = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1", "PR-AUC", "CV Recall", "CV Precision", "CV PR-AUC"]
    st.markdown("**Model comparison** (test = 20% unseen schools; CV = 5-fold on the 80% training schools)")
    st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns[1:]}).highlight_max(subset=["Recall", "Precision", "F1", "PR-AUC"], color="#d9f0ec"),
                 hide_index=True, width="stretch")
    long = comp.melt(id_vars="model", value_vars=["test_accuracy", "test_precision", "test_recall", "test_f1", "test_pr_auc"],
                     var_name="metric", value_name="score")
    long["metric"] = long["metric"].str.replace("test_", "").str.replace("_", "-").str.upper()
    fig = px.bar(long, x="metric", y="score", color="model", barmode="group", title="Test-set metrics by model",
                 color_discrete_sequence=[GREY, NAVY, TEAL, "#e09f3e"])
    fig.add_hline(y=TARGET_RECALL, line_dash="dot", line_color=RED, annotation_text="recall target 0.75")
    fig.update_layout(height=380, yaxis_range=[0, 1]); st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    with a:
        m = st.selectbox("Confusion matrix for", comp["model"].tolist(), index=comp["model"].tolist().index(best))
        r = comp[comp["model"] == m].iloc[0]
        z = [[r["TN"], r["FP"]], [r["FN"], r["TP"]]]
        fig = px.imshow(z, text_auto=True, x=["Predicted higher", "Predicted lower"], y=["Actual higher", "Actual lower"],
                        color_continuous_scale="Blues", title=f"Confusion matrix - {m}")
        fig.update_layout(height=360, coloraxis_showscale=False); st.plotly_chart(fig, width="stretch")
        st.caption(f"False negatives (missed lower-performing schools): **{int(r['FN'])}** · False positives (unnecessary flags): **{int(r['FP'])}**")
    with b:
        st.image(str(RESULTS_DIR / "pr_curves.png"), caption="Precision-Recall curves on the test set (dashed = share of lower-performing schools)")
    a, b = st.columns(2)
    imp = res["imp"].head(10).iloc[::-1]
    with a:
        fig = px.bar(imp, x="importance", y="label", orientation="h", color_discrete_sequence=[NAVY],
                     title=f"What drives the {best} (permutation importance)")
        fig.update_layout(height=380, yaxis_title="", xaxis_title="Drop in PR-AUC when shuffled"); st.plotly_chart(fig, width="stretch")
    with b:
        st.markdown("**Extra check: train on 2016–2018, test on 2019**")
        tm = res["time"].copy(); tm.columns = ["Model", "Accuracy", "Precision", "Recall", "F1", "PR-AUC"]
        st.dataframe(tm.style.format({c: "{:.3f}" for c in tm.columns[1:]}), hide_index=True, width="stretch")
        st.caption("This mimics real use: learn from the past, predict a new year. Results stay similar, which is reassuring.")
    with st.expander("How was this evaluated? (for the viva)"):
        st.markdown(f"""
- **Label:** lower-performing = pass % in the bottom 25% of Lahore public high schools in that year.
- **Features:** last year's results (pass %, A+/A share, candidates, rank, trend), school gender and tehsil, plus **simulated** SIS indicators. Same-year results are never used → no leakage.
- **Split:** 80/20 stratified, **by school**, so a test school is never seen in training.
- **5-fold CV** on the training part chooses the decision threshold (recall ≥ {CV_RECALL_GOAL} in CV). The test set is scored once.
- **Baseline** predicts every school as higher-performing → recall 0.
""")

# ================================================================== D. PREDICTION TOOL
def show_prediction(row, extra_note=""):
    base, contrib = contributions(row)
    low = base >= THR
    a, b = st.columns([1, 1.2])
    with a:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=base * 100, number={"suffix": "%"},
                title={"text": "Probability of being lower-performing"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if low else TEAL},
                       "threshold": {"line": {"color": "black", "width": 3}, "value": THR * 100}}))
        fig.update_layout(height=280, margin=dict(t=60, b=10)); st.plotly_chart(fig, width="stretch")
        st.caption(f"Black line = decision threshold ({THR:.2f}), chosen to catch at least ~80% of lower-performing schools in cross-validation.")
    with b:
        color = RED if low else TEAL
        label = "Priority for Educational Review" if low else "Regular Monitoring"
        sub = ("Predicted LOWER-performing. Recommend a review visit and checking teacher and resource gaps." if low
               else "Predicted HIGHER-performing. Keep normal monitoring and re-check after next results.")
        st.markdown(f'<div class="rec" style="background:{color}">{"🔴" if low else "🟢"} {label}<small>{sub}</small></div>', unsafe_allow_html=True)
        st.write("")
        top = contrib.reindex(contrib["Effect on risk"].abs().sort_values(ascending=False).index).head(6).iloc[::-1]
        top["dir"] = np.where(top["Effect on risk"] > 0, "Raises risk", "Lowers risk")
        fig = px.bar(top, x="Effect on risk", y="Indicator", orientation="h", color="dir",
                     color_discrete_map={"Raises risk": RED, "Lowers risk": TEAL}, title="Main indicators behind this prediction")
        fig.update_layout(height=300, legend_title="", yaxis_title="", xaxis_title="Change in risk vs a typical school")
        st.plotly_chart(fig, width="stretch")
    st.caption("Indicators marked (simulated) are dummy values and carry no real information about the school. How to read: each indicator is swapped with the typical (median) value; the change in predicted risk shows its push. " + extra_note)


with t4:
    mode = st.radio("Choose input", ["Select an existing school", "Enter a hypothetical school"], horizontal=True)
    if mode == "Select an existing school":
        pf = prof[prof["tehsil"].isin(tehsil_sel) & prof["gender"].isin(gender_sel) & prof["level"].isin(level_sel)]
        if names:
            pf = pf[pf["school_name"].isin(names)]
        if pf.empty:
            st.warning("No schools match the sidebar filters.")
        else:
            pick = st.selectbox("School (sidebar filters apply)", sorted(pf["school_name"]))
            row = pf[pf["school_name"] == pick].iloc[[0]]
            hist = df[df["school_id"] == row["school_id"].iloc[0]].sort_values("year")
            st.markdown(f"##### Existing indicators — {pick}")
            c = st.columns(6)
            r = row.iloc[0]
            for col, (l, v) in zip(c, [("Last pass %", f"{r.prev_pass_pct:.1f}"), ("Last rank", f"{r.prev_rank_pct:.0f}/100"),
                                       ("Candidates", f"{r.prev_appeared:.0f}"), ("Enrollment (sim.)", f"{r.enrollment:.0f}"),
                                       ("Teachers (sim.)", f"{r.teachers_in_place:.0f}"), ("Vacancies (sim.)", f"{r.teacher_vacancies:.0f}")]):
                with col: kpi(l, v)
            st.caption(f"{r.gender} school · {r.tehsil} · predicting {int(r.predict_year)} (based on {int(r.predict_year) - 1} results)")
            fig = px.line(hist, x="year", y="pass_pct", markers=True, title="Pass % history", color_discrete_sequence=[NAVY])
            fig.update_layout(height=250, xaxis=dict(dtick=1), margin=dict(t=40)); st.plotly_chart(fig, width="stretch")
            show_prediction(row)
    else:
        st.caption("Enter last year's information for a school. Values are checked against the ranges seen in training.")
        last_pass = df[df["year"] == df["year"].max()]["pass_pct"]
        c1, c2, c3 = st.columns(3)
        with c1:
            pp = st.number_input("Last year's pass %", 0.0, 100.0, 70.0, 0.5)
            aa = st.number_input("Last year's A+/A share %", 0.0, 100.0, 15.0, 0.5)
            ap = st.number_input("Last year's candidates", 1, 600, 80)
        with c2:
            hm = st.number_input("Average pass % of all past years", 0.0, 100.0, 72.0, 0.5)
            prior = st.number_input("Years of past results", 1, 5, 3)
            tr = st.number_input("Pass % change (last yr vs year before)", -60.0, 60.0, 0.0, 1.0)
        with c3:
            gen = st.selectbox("School gender", ["Girls", "Boys", "Co-education"])
            teh = st.selectbox("Tehsil", sorted(df["tehsil"].unique()))
            enr = st.number_input("Enrollment", 30, 3000, 500, 10)
            tch = st.number_input("Teachers in place", 4, 120, 14)
            vac = st.number_input("Teacher vacancies", 0, 30, 2)
        rank = float((last_pass < pp).mean() * 100)
        thr_last = last_pass.quantile(LOW_QUANTILE)
        row = pd.DataFrame([dict(prev_pass_pct=pp, prev_pct_A_plus_A=aa, prev_appeared=ap, prev_rank_pct=rank,
                                 prev_low=int(pp <= thr_last), hist_mean_pass=hm, trend=tr, n_prior_years=prior,
                                 enrollment=enr, teachers_in_place=tch, teacher_vacancies=vac,
                                 student_teacher_ratio=round(enr / tch, 1), vacancy_rate=round(vac / (tch + vac) * 100, 1),
                                 gender=gen, tehsil=teh)])
        st.caption(f"Auto-calculated: student-teacher ratio {row.student_teacher_ratio[0]}, vacancy rate {row.vacancy_rate[0]}%, "
                   f"rank {rank:.0f}/100 among {int(df['year'].max())} schools, was-lower-last-year = {'yes' if row.prev_low[0] else 'no'}.")
        show_prediction(row, "Hypothetical input - not a real school.")

# ================================================================== PRIORITY LIST
with t5:
    st.markdown("#### Predicted risk for the next exam year")
    pl = apply(prof, "predicted_category")
    st.caption(f"Based on {int(prof.predict_year.iloc[0]) - 1} results. The 'Performance category' filter here applies to the **predicted** category.")
    c = st.columns(3)
    with c[0]: kpi("Schools listed", f"{len(pl):,}")
    with c[1]: kpi("Flagged for review", f"{(pl.predicted_category=='Lower-performing').sum():,}", "red")
    with c[2]: kpi("Regular monitoring", f"{(pl.predicted_category=='Higher-performing').sum():,}", "teal")
    out = pl.sort_values("risk_probability", ascending=False)[["school_name", "tehsil", "gender", "prev_pass_pct", "enrollment",
            "teacher_vacancies", "student_teacher_ratio", "risk_probability", "recommendation"]].rename(columns={
            "school_name": "School", "tehsil": "Tehsil", "gender": "Gender", "prev_pass_pct": "Last pass %", "enrollment": "Enrollment (sim.)",
            "teacher_vacancies": "Vacancies (sim.)", "student_teacher_ratio": "Student-teacher ratio (sim.)",
            "risk_probability": "Risk", "recommendation": "Recommendation"})
    st.dataframe(out, hide_index=True, width="stretch", height=480,
                 column_config={"Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.2f")})
    st.download_button("⬇️ Download list (CSV)", out.to_csv(index=False).encode(), "priority_list.csv", "text/csv")

st.markdown("---")
st.caption("Student project · Enrollment, teachers, vacancies and ratio are SIMULATED, not official SIS records. Predictions support, not replace, officer judgement.")

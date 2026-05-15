"""
Student Percentile Predictor — Streamlit UI
============================================
Run locally:   streamlit run app.py
Deploy:        push this repo to GitHub then connect at https://share.streamlit.io
"""

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Student Percentile Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Custom CSS — clean, academic, distinctive (not generic Streamlit)
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
        }
        h1, h2, h3, .display-font {
            font-family: 'Fraunces', serif !important;
            letter-spacing: -0.02em;
        }

        /* Hero banner */
        .hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #312e81 100%);
            color: #f8fafc;
            padding: 2.5rem 2.5rem 2rem 2.5rem;
            border-radius: 18px;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 40px rgba(15,23,42,0.18);
        }
        .hero h1 {
            color: #f8fafc;
            font-size: 2.6rem;
            margin: 0 0 .35rem 0;
            font-weight: 600;
        }
        .hero p {
            color: #cbd5e1;
            font-size: 1.05rem;
            margin: 0;
            max-width: 720px;
            line-height: 1.55;
        }
        .hero .pill {
            display: inline-block;
            font-family: 'Inter', sans-serif;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            background: rgba(248,250,252,0.12);
            color: #e0e7ff;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            border: 1px solid rgba(248,250,252,0.18);
            margin-bottom: 0.9rem;
        }

        /* Section headers */
        .section-title {
            font-family: 'Fraunces', serif;
            font-size: 1.35rem;
            font-weight: 600;
            color: #0f172a;
            margin: 1.5rem 0 0.5rem 0;
            padding-bottom: 0.4rem;
            border-bottom: 2px solid #e2e8f0;
        }

        /* Prediction result card */
        .result-card {
            background: linear-gradient(135deg, #f0f9ff 0%, #ede9fe 100%);
            border: 1px solid #c7d2fe;
            border-radius: 16px;
            padding: 2rem 2rem;
            text-align: center;
            margin: 1rem 0;
        }
        .result-card .label {
            font-family: 'Inter', sans-serif;
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #4338ca;
            margin-bottom: 0.5rem;
        }
        .result-card .value {
            font-family: 'Fraunces', serif;
            font-size: 4.5rem;
            font-weight: 600;
            color: #1e1b4b;
            line-height: 1;
            margin: 0.2rem 0;
        }
        .result-card .suffix {
            font-size: 1.5rem;
            color: #6366f1;
            font-weight: 500;
        }
        .result-card .interpretation {
            font-family: 'Inter', sans-serif;
            color: #475569;
            font-size: 0.95rem;
            margin-top: 0.6rem;
            line-height: 1.5;
        }

        /* Metric badges (sidebar) */
        .metric-row {
            display: flex;
            justify-content: space-between;
            padding: 0.4rem 0;
            border-bottom: 1px dashed #cbd5e1;
            font-size: 0.9rem;
        }
        .metric-row:last-child { border-bottom: none; }
        .metric-row .k { color: #64748b; }
        .metric-row .v { color: #0f172a; font-weight: 600; font-variant-numeric: tabular-nums; }

        /* Sidebar tweaks */
        [data-testid="stSidebar"] {
            background: #fafaf9;
            border-right: 1px solid #e7e5e4;
        }

        /* Footer */
        .footer {
            text-align: center;
            color: #94a3b8;
            font-size: 0.82rem;
            padding: 2rem 0 0.5rem 0;
            border-top: 1px solid #e2e8f0;
            margin-top: 2.5rem;
        }

        /* Buttons */
        .stButton button {
            background: #1e293b !important;
            color: #f8fafc !important;
            font-weight: 600 !important;
            letter-spacing: 0.02em;
            padding: 0.6rem 1.6rem !important;
            border-radius: 10px !important;
            border: none !important;
            box-shadow: 0 4px 14px rgba(30,41,59,0.18);
            transition: all 0.2s ease;
        }
        .stButton button:hover {
            background: #312e81 !important;
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(49,46,129,0.25);
        }

        /* Hide Streamlit branding for cleaner look */
        #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Load model + metadata
# --------------------------------------------------------------------------- #
MODEL_DIR  = Path("saved_model")
MODEL_PATH = MODEL_DIR / "percentile_pipeline_best.joblib"
META_PATH  = MODEL_DIR / "metadata.joblib"


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error(
            "🚫 **Model not found.** Run `python train_model.py` once to generate "
            "`saved_model/percentile_pipeline_best.joblib` and `metadata.joblib`."
        )
        st.stop()
    return joblib.load(MODEL_PATH), joblib.load(META_PATH)


pipeline, meta = load_artifacts()


# --------------------------------------------------------------------------- #
# Feature-engineering helper — MUST mirror train_model.py exactly
# --------------------------------------------------------------------------- #
def engineer(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    mocks = d[["mock1_score", "mock2_score", "mock3_score"]]
    d["mock_improvement"]  = d["mock3_score"] - d["mock1_score"]
    d["mock_consistency"]  = mocks.std(axis=1)
    d["mock_max"]          = mocks.max(axis=1)
    d["mock_min"]          = mocks.min(axis=1)
    d["academic_avg"]      = (d["10th_percentage"] + d["12th_percentage"]) / 2
    d["academic_progress"] = d["12th_percentage"] - d["10th_percentage"]
    sh  = d["study_hours_per_day"].fillna(d["study_hours_per_day"].median()
                                          if d["study_hours_per_day"].notna().any() else 3.0)
    am  = d["avg_mock_score"].fillna(mocks.mean(axis=1))
    d["study_x_attendance"] = sh * d["attendance_percentage"] / 100.0
    d["mock_x_attendance"]  = am * d["attendance_percentage"] / 100.0
    return d


def interpret(p: float) -> str:
    if p >= 90: return "Outstanding — top 10% of cohort. Likely a strong candidate for premier programs."
    if p >= 75: return "Excellent — well above average. Solid performance with room to push higher."
    if p >= 50: return "Above average — performing better than half the cohort."
    if p >= 25: return "Below average — there's clear scope for improvement, especially in mock-test consistency."
    return "Significant gap — recommend focused intervention on study habits, attendance, and test preparation."


# --------------------------------------------------------------------------- #
# Sidebar — project meta, model performance
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🎓 Project")
    st.markdown(
        "**Student Percentile Predictor**  \n"
        "Final-year ML project predicting student exam percentile from academic, "
        "demographic, and behavioral features."
    )

    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    m = meta["metrics"]
    st.markdown(
        f"""
        <div class="metric-row"><span class="k">R² Score</span><span class="v">{m['R2']:.4f}</span></div>
        <div class="metric-row"><span class="k">MAE</span><span class="v">{m['MAE']:.3f}</span></div>
        <div class="metric-row"><span class="k">RMSE</span><span class="v">{m['RMSE']:.3f}</span></div>
        <div class="metric-row"><span class="k">Baseline R² (LightGBM)</span><span class="v">{m['baseline_R2']:.4f}</span></div>
        <div class="metric-row"><span class="k">Improvement</span><span class="v">+{m['R2']-m['baseline_R2']:.4f}</span></div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 🧠 Architecture")
    st.markdown(
        "**Stacked Ensemble**  \n"
        "• ElasticNet (poly degree-2)  \n"
        "• Ridge Regression  \n"
        "• HistGradientBoosting  \n"
        "• RandomForest  \n"
        "**Meta-learner**: Ridge"
    )

    st.markdown("---")
    st.markdown("### 🗂️ Dataset")
    st.markdown(
        "**10,000 synthetic students**  \n"
        "16 features → 1 target (percentile 0-100)"
    )
    st.markdown("---")
    st.caption("Built with scikit-learn & Streamlit")


# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero">
        <div class="pill">Machine Learning · Regression · Stacked Ensemble</div>
        <h1>Student Percentile Predictor</h1>
        <p>Estimate a student's percentile from their academic record, mock-test history,
        attendance, and study habits — backed by a stacked-ensemble model trained on 10,000 records.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_predict, tab_insights, tab_about = st.tabs(
    ["🔮 Predict", "📈 Model Insights", "ℹ️ About"]
)

# =========================================================================== #
# TAB 1 — PREDICT
# =========================================================================== #
with tab_predict:
    choices = meta["categorical_choices"]

    # ---------- ACADEMIC HISTORY ---------- #
    st.markdown('<div class="section-title">📚 Academic History</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    age          = c1.number_input("Age", min_value=15, max_value=25, value=18, step=1)
    p10          = c2.slider("10th-class %", 0.0, 100.0, 75.0, 0.1)
    p12          = c3.slider("12th-class %", 0.0, 100.0, 75.0, 0.1)

    # ---------- MOCK TESTS ---------- #
    st.markdown('<div class="section-title">📝 Mock Test Scores</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    mock1 = c1.slider("Mock 1", 0.0, 100.0, 70.0, 0.1)
    mock2 = c2.slider("Mock 2", 0.0, 100.0, 72.0, 0.1)
    mock3 = c3.slider("Mock 3", 0.0, 100.0, 75.0, 0.1)
    avg_mock_computed = round((mock1 + mock2 + mock3) / 3, 2)
    st.caption(f"⚙️ Auto-computed average mock score: **{avg_mock_computed}**")

    # ---------- STUDY HABITS ---------- #
    st.markdown('<div class="section-title">⏱️ Study Habits & Engagement</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    study_hours       = c1.slider("Study hours / day", 0.0, 12.0, 4.0, 0.1)
    attendance        = c2.slider("Attendance %", 0.0, 100.0, 85.0, 0.1)
    extracurricular   = c3.number_input("Extracurricular activities", 0, 10, 1, 1)
    c4, c5 = st.columns(2)
    coaching          = c4.radio("Coaching attended?", ["No", "Yes"], horizontal=True)
    parent_edu        = c5.select_slider(
        "Parent education level (1=lowest, 5=highest)",
        options=[1, 2, 3, 4, 5], value=3,
    )

    # ---------- DEMOGRAPHICS ---------- #
    st.markdown('<div class="section-title">👤 Demographics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    gender         = c1.selectbox("Gender",          choices["gender"])
    caste          = c2.selectbox("Caste category",  choices["caste"])
    school_type    = c3.selectbox("School type",     choices["school_type"])
    socioeconomic  = c4.selectbox("Socioeconomic",   choices["socioeconomic_status"])

    st.markdown("<br>", unsafe_allow_html=True)

    # ---------- PREDICT ---------- #
    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])
    with btn_col2:
        clicked = st.button("🚀 Predict Percentile", use_container_width=True)

    if clicked:
        row = {
            "age": age,
            "gender": gender,
            "caste": caste,
            "school_type": school_type,
            "socioeconomic_status": socioeconomic,
            "parent_education_level": float(parent_edu),
            "10th_percentage": p10,
            "12th_percentage": p12,
            "study_hours_per_day": study_hours,
            "coaching_attended": 1 if coaching == "Yes" else 0,
            "mock1_score": mock1,
            "mock2_score": mock2,
            "mock3_score": mock3,
            "avg_mock_score": avg_mock_computed,
            "attendance_percentage": attendance,
            "extracurricular_count": extracurricular,
        }
        df_in = engineer(pd.DataFrame([row]))
        df_in = df_in[meta["categorical_cols"] + meta["engineered_numeric_cols"]]
        pred = float(np.clip(pipeline.predict(df_in)[0], 0, 100))

        st.markdown(
            f"""
            <div class="result-card">
                <div class="label">Predicted Percentile</div>
                <div class="value">{pred:.1f}<span class="suffix">/100</span></div>
                <div class="interpretation">{interpret(pred)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # progress strip
        st.progress(pred / 100.0)

        # contextual breakdown
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Academic Avg",  f"{(p10+p12)/2:.1f}%")
        e2.metric("Avg Mock",      f"{avg_mock_computed:.1f}")
        e3.metric("Mock Trend",    f"{mock3-mock1:+.1f}",
                  delta_color="normal" if mock3 >= mock1 else "inverse")
        e4.metric("Attendance",    f"{attendance:.0f}%")

        with st.expander("🔍 See the engineered feature row sent to the model"):
            st.dataframe(df_in.T.rename(columns={0: "value"}), use_container_width=True)

# =========================================================================== #
# TAB 2 — MODEL INSIGHTS
# =========================================================================== #
with tab_insights:
    st.markdown('<div class="section-title">Held-out Test-Set Metrics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² Score",  f"{m['R2']:.4f}",
              delta=f"+{m['R2']-m['baseline_R2']:.4f} vs baseline")
    c2.metric("MAE",       f"{m['MAE']:.3f}",
              delta=f"{m['MAE']-m['baseline_MAE']:.3f}", delta_color="inverse")
    c3.metric("RMSE",      f"{m['RMSE']:.3f}")
    c4.metric("Train size", "8,000 / 2,000 split")

    st.markdown('<div class="section-title">Base Learners (held-out)</div>', unsafe_allow_html=True)
    indiv = pd.DataFrame(meta["individual_models"]).T
    indiv.columns = ["R²", "MAE", "RMSE"]
    indiv = indiv.round(4)
    st.dataframe(indiv, use_container_width=True)
    st.caption(
        "The stacking meta-learner combines all four — it doesn't always beat the strongest "
        "base learner by a huge margin, but it is more robust to overfitting."
    )

    plots_dir = MODEL_DIR / "plots"
    if plots_dir.exists():
        st.markdown('<div class="section-title">Diagnostic Plots</div>', unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        actual_vs = plots_dir / "actual_vs_predicted.png"
        residuals = plots_dir / "residuals.png"
        bucket    = plots_dir / "bucket_confusion.png"
        fi        = plots_dir / "feature_importance.png"
        if actual_vs.exists(): p1.image(str(actual_vs), caption="Actual vs Predicted")
        if residuals.exists(): p2.image(str(residuals), caption="Residual Distribution")
        p3, p4 = st.columns(2)
        if bucket.exists(): p3.image(str(bucket), caption="Percentile-Bucket Confusion Heatmap")
        if fi.exists():     p4.image(str(fi),     caption="Top-15 Feature Importances")
    else:
        st.info("Plots will appear here after running `python train_model.py`.")

# =========================================================================== #
# TAB 3 — ABOUT
# =========================================================================== #
with tab_about:
    st.markdown(
        """
        ### Project overview
        This project predicts a student's exam **percentile (0–100)** from sixteen features
        spanning academic history, mock-test performance, demographics, and study habits.
        It's a supervised regression problem on a synthetic dataset of 10,000 students.

        ### What's improved over the baseline
        The original notebook used `RandomizedSearchCV` over **RandomForest** and **LightGBM**
        and selected the better of the two (LightGBM, R² ≈ 0.5848, MAE ≈ 15.17).

        This deployment improves on that by:

        1. **Feature engineering** — eight derived features capturing mock-test trajectory
           (improvement, consistency, max, min), academic averages, academic progress
           (12th − 10th), and two interaction terms (`study × attendance`,
           `mock_avg × attendance`).
        2. **Polynomial interactions** — pairwise interactions of all numeric features for
           the ElasticNet base learner.
        3. **Stacked ensemble** — four heterogeneous base learners (ElasticNet+poly, Ridge,
           HistGradientBoosting, RandomForest) blended by a Ridge meta-learner via 3-fold CV.

        ### Why R² caps around 0.59
        The dataset is synthetically generated with intentional noise. Even a perfect model
        cannot exceed the irreducible noise floor — that's why all approaches converge near
        R² ≈ 0.58 – 0.60. The MAE of ~15 percentile points reflects this noise, not the
        model's capacity.

        ### Tech stack
        `Python` · `pandas` · `scikit-learn` · `LightGBM` *(in notebook)* · `Streamlit` · `joblib`

        ### File structure
        ```
        Student-Percentile-Predictor/
        ├── app.py                       ← this Streamlit UI
        ├── train_model.py               ← improved training pipeline
        ├── requirements.txt
        ├── README.md
        ├── data/
        │   └── students_synthetic_10000.csv
        ├── saved_model/
        │   ├── percentile_pipeline_best.joblib
        │   ├── metadata.joblib
        │   ├── metadata.json
        │   └── plots/
        │       ├── actual_vs_predicted.png
        │       ├── residuals.png
        │       ├── bucket_confusion.png
        │       └── feature_importance.png
        └── notebooks/
            └── Student_Performance_Prediction.ipynb   ← original notebook
        ```
        """
    )

# --------------------------------------------------------------------------- #
# Footer
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="footer">Final-year project &nbsp;·&nbsp; Built with scikit-learn + Streamlit</div>',
    unsafe_allow_html=True,
)

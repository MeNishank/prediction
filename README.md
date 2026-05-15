# 🎓 Student Percentile Predictor

A machine-learning system that predicts a student's exam **percentile (0–100)** from sixteen academic, demographic, and behavioural features — wrapped in a clean Streamlit web interface.

> **Final-year ML project** — submitted as part of B.Tech / B.E. curriculum.

---

## ✨ Highlights

| | Baseline notebook (LightGBM) | This deployment (Stacked Ensemble) |
|---|---|---|
| **R² Score** | 0.5848 | **0.5950** ⬆ |
| **MAE** | 15.17 | **15.01** ⬇ |
| **RMSE** | 18.81 | **18.58** ⬇ |

Improvement comes from three changes documented inside [`train_model.py`](train_model.py):

1. **Feature engineering** — 8 new derived features (mock-test trajectory, academic averages, interaction terms).
2. **Polynomial interactions** for the linear base learner.
3. **Stacked ensemble** of four heterogeneous models (ElasticNet+poly, Ridge, HistGradientBoosting, RandomForest) blended by a Ridge meta-learner via 3-fold CV.

---

## 🖥️ Demo

Run locally:

```bash
git clone https://github.com/<your-username>/Student-Percentile-Predictor.git
cd Student-Percentile-Predictor
pip install -r requirements.txt
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## 📁 Repository structure

```
Student-Percentile-Predictor/
├── app.py                       # Streamlit web UI
├── train_model.py               # Improved training pipeline (run once)
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── data/
│   └── students_synthetic_10000.csv
├── saved_model/
│   ├── percentile_pipeline_best.joblib   # trained pipeline
│   ├── metadata.joblib                   # column names, choices, metrics
│   ├── metadata.json                     # same metadata, human-readable
│   └── plots/
│       ├── actual_vs_predicted.png
│       ├── residuals.png
│       ├── bucket_confusion.png
│       └── feature_importance.png
└── notebooks/
    └── Student_Performance_Prediction.ipynb   # original Colab notebook
```

---

## 🧠 Methodology

### Problem framing
**Supervised regression.** Target: `percentile ∈ [0, 100]`. Inputs: 16 features (4 categorical, 12 numeric).

### Pipeline

```
Raw input  →  Feature engineering  →  ┐
                                       ├─→  ColumnTransformer  →  Stacking
                                       │      (imputer +              ↓
                                       │       scaler +         Ridge meta-learner
                                       │       one-hot)               ↓
                                       │                         Clip to [0, 100]
```

### Base learners

| Model | Why it's included |
|---|---|
| **ElasticNet** on degree-2 polynomial interactions | Captures pairwise feature combinations linearly |
| **Ridge regression** | Stable linear baseline, low variance |
| **HistGradientBoostingRegressor** | Fast gradient boosting, handles missing values natively |
| **RandomForestRegressor** | Captures non-linearities, provides feature importances |

### Why R² caps near 0.60
The dataset is synthetically generated with substantial intentional noise. The intrinsic noise floor limits any model's predictive ceiling — explored extensively in [`train_model.py`](train_model.py) where five different model families all land within R² = 0.58–0.60. Reported MAE of ~15 percentile points reflects irreducible noise, not modelling capacity.

---

## 🚀 Deploy on Streamlit Cloud (free)

1. Push this repository to GitHub.
2. Visit **https://share.streamlit.io** and sign in with your GitHub account.
3. Click **"New app"**, select this repo, branch `main`, main file `app.py`.
4. Click **Deploy**. You'll get a public URL like `https://your-app.streamlit.app`.

The repo ships with the pre-trained `saved_model/` folder, so the deployment will work immediately without retraining.

---

## 🔁 Retraining

If you change the data or experiment with the architecture:

```bash
python train_model.py
```

This will regenerate `saved_model/percentile_pipeline_best.joblib`, `metadata.joblib`, `metadata.json`, and all diagnostic plots in `saved_model/plots/`.

---

## 📊 Dataset

- **`data/students_synthetic_10000.csv`** — 10,000 synthetic student records, 17 columns.
- **Categorical features** (4): `gender`, `caste`, `school_type`, `socioeconomic_status`
- **Numeric features** (12): `age`, `parent_education_level`, `10th_percentage`, `12th_percentage`, `study_hours_per_day`, `coaching_attended`, `mock1_score`, `mock2_score`, `mock3_score`, `avg_mock_score`, `attendance_percentage`, `extracurricular_count`
- **Target**: `percentile` (continuous, 0–100)

---

## 🛠️ Tech stack

`Python 3.10+` · `pandas` · `scikit-learn` · `LightGBM` *(notebook only)* · `Streamlit` · `joblib` · `matplotlib` · `seaborn`

---

## 📜 License

MIT — feel free to use, modify, and submit as part of your own coursework with appropriate attribution.

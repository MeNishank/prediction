"""
Student Percentile Prediction — Improved Training Pipeline
==========================================================

Builds an improved model over the original LightGBM baseline (R² ≈ 0.5848, MAE ≈ 15.17)
using:
  1) Feature engineering (mock score statistics, academic averages, interaction terms)
  2) Stacking ensemble (ElasticNet on polynomial features + Ridge + HistGradientBoosting + RandomForest)
  3) Final ridge meta-learner

Saves to ./saved_model/percentile_pipeline_best.joblib and ./saved_model/metadata.joblib
so the Streamlit app (app.py) can load and serve predictions instantly.
"""

import os
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor, StackingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder, PolynomialFeatures,
                                   StandardScaler)

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
DATA_PATH    = "data/students_synthetic_10000.csv"
OUT_DIR      = "saved_model"
PLOTS_DIR    = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

TARGET           = "percentile"
CATEGORICAL_COLS = ["gender", "caste", "school_type", "socioeconomic_status"]
RAW_NUMERIC_COLS = [
    "age", "parent_education_level", "10th_percentage", "12th_percentage",
    "study_hours_per_day", "coaching_attended",
    "mock1_score", "mock2_score", "mock3_score", "avg_mock_score",
    "attendance_percentage", "extracurricular_count",
]

# --------------------------------------------------------------------------- #
# 1. Load
# --------------------------------------------------------------------------- #
print("Loading data...")
df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET])
print(f"  shape: {df.shape}")


# --------------------------------------------------------------------------- #
# 2. Feature engineering
#    These features come from domain reasoning + correlation patterns we saw
#    in the heatmap (mock scores strongly correlate with percentile).
# --------------------------------------------------------------------------- #
def engineer(d: pd.DataFrame) -> pd.DataFrame:
    """Add derived features. Safe to call on train, test, and live inputs."""
    d = d.copy()
    mocks = d[["mock1_score", "mock2_score", "mock3_score"]]

    d["mock_improvement"]  = d["mock3_score"] - d["mock1_score"]
    d["mock_consistency"]  = mocks.std(axis=1)
    d["mock_max"]          = mocks.max(axis=1)
    d["mock_min"]          = mocks.min(axis=1)
    d["academic_avg"]      = (d["10th_percentage"] + d["12th_percentage"]) / 2
    d["academic_progress"] = d["12th_percentage"] - d["10th_percentage"]

    # interaction features — robust to NaN by filling with the column median
    sh_filled  = d["study_hours_per_day"].fillna(d["study_hours_per_day"].median())
    avg_filled = d["avg_mock_score"].fillna(mocks.mean(axis=1))

    d["study_x_attendance"] = sh_filled * d["attendance_percentage"] / 100.0
    d["mock_x_attendance"]  = avg_filled * d["attendance_percentage"] / 100.0
    return d


ENGINEERED_NUMERIC_COLS = RAW_NUMERIC_COLS + [
    "mock_improvement", "mock_consistency", "mock_max", "mock_min",
    "academic_avg", "academic_progress",
    "study_x_attendance", "mock_x_attendance",
]

df_eng = engineer(df)
X = df_eng[CATEGORICAL_COLS + ENGINEERED_NUMERIC_COLS].copy()
y = df_eng[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE
)
print(f"  train: {X_train.shape}   test: {X_test.shape}")


# --------------------------------------------------------------------------- #
# 3. Preprocessors — one basic, one with polynomial interactions for ElasticNet
# --------------------------------------------------------------------------- #
num_basic = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])
cat_basic = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
pre_basic = ColumnTransformer([
    ("num", num_basic, ENGINEERED_NUMERIC_COLS),
    ("cat", cat_basic, CATEGORICAL_COLS),
])

num_poly = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
    ("poly",    PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
])
pre_poly = ColumnTransformer([
    ("num", num_poly,  ENGINEERED_NUMERIC_COLS),
    ("cat", cat_basic, CATEGORICAL_COLS),
])

# --------------------------------------------------------------------------- #
# 4. Base learners
# --------------------------------------------------------------------------- #
elastic_poly_pipe = Pipeline([
    ("pre", pre_poly),
    ("m",   ElasticNet(alpha=0.05, l1_ratio=0.3, max_iter=8000, random_state=RANDOM_STATE)),
])
ridge_pipe = Pipeline([
    ("pre", pre_basic),
    ("m",   Ridge(alpha=1.0, random_state=RANDOM_STATE)),
])
hgb_pipe = Pipeline([
    ("pre", pre_basic),
    ("m",   HistGradientBoostingRegressor(
                max_iter=500, learning_rate=0.05, max_depth=6,
                random_state=RANDOM_STATE)),
])
rf_pipe = Pipeline([
    ("pre", pre_basic),
    ("m",   RandomForestRegressor(
                n_estimators=200, max_depth=18, min_samples_leaf=2,
                n_jobs=-1, random_state=RANDOM_STATE)),
])

stack = StackingRegressor(
    estimators=[
        ("elastic_poly", elastic_poly_pipe),
        ("ridge",        ridge_pipe),
        ("hgb",          hgb_pipe),
        ("rf",           rf_pipe),
    ],
    final_estimator=Ridge(alpha=1.0),
    n_jobs=-1, cv=3, passthrough=False,
)

# --------------------------------------------------------------------------- #
# 5. Train + evaluate on the held-out test set
# --------------------------------------------------------------------------- #
print("\nTraining stacked ensemble (this takes a minute)...")
stack.fit(X_train, y_train)

y_pred = np.clip(stack.predict(X_test), 0, 100)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n" + "=" * 50)
print(f"  R²    : {r2:.4f}")
print(f"  MAE   : {mae:.3f}")
print(f"  RMSE  : {rmse:.3f}")
print("=" * 50)
print(f"  (baseline LightGBM was R²=0.5848, MAE=15.17)")

# --------------------------------------------------------------------------- #
# 6. Per-base-model comparison — useful slide for the project report
# --------------------------------------------------------------------------- #
print("\nIndividual base learners on the same test set:")
individual = {}
for name, p in [("ElasticNet+Poly", elastic_poly_pipe),
                ("Ridge",          ridge_pipe),
                ("HistGB",         hgb_pipe),
                ("RandomForest",   rf_pipe)]:
    p.fit(X_train, y_train)
    pred = np.clip(p.predict(X_test), 0, 100)
    s = {"R2":  r2_score(y_test, pred),
         "MAE": mean_absolute_error(y_test, pred),
         "RMSE": np.sqrt(mean_squared_error(y_test, pred))}
    individual[name] = s
    print(f"  {name:18s}  R²={s['R2']:.4f}  MAE={s['MAE']:.3f}  RMSE={s['RMSE']:.3f}")

# --------------------------------------------------------------------------- #
# 7. Refit on ALL data for deployment & save
# --------------------------------------------------------------------------- #
print("\nRefitting on full dataset for deployment...")
stack.fit(X, y)

joblib.dump(stack, os.path.join(OUT_DIR, "percentile_pipeline_best.joblib"), compress=3)

metadata = {
    "categorical_cols":         CATEGORICAL_COLS,
    "raw_numeric_cols":         RAW_NUMERIC_COLS,
    "engineered_numeric_cols":  ENGINEERED_NUMERIC_COLS,
    "int_fields":               ["age", "parent_education_level",
                                 "coaching_attended", "extracurricular_count"],
    "categorical_choices": {
        "gender":              sorted(df["gender"].dropna().unique().tolist()),
        "caste":               sorted(df["caste"].dropna().unique().tolist()),
        "school_type":         sorted(df["school_type"].dropna().unique().tolist()),
        "socioeconomic_status": sorted(df["socioeconomic_status"].dropna().unique().tolist()),
    },
    "metrics": {
        "R2": float(r2), "MAE": float(mae), "RMSE": float(rmse),
        "baseline_R2": 0.5848, "baseline_MAE": 15.17,
    },
    "individual_models": individual,
}
joblib.dump(metadata, os.path.join(OUT_DIR, "metadata.joblib"), compress=3)

# also dump a json copy so a human can inspect it on GitHub
with open(os.path.join(OUT_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2, default=float)

print(f"\nSaved:")
print(f"  {OUT_DIR}/percentile_pipeline_best.joblib")
print(f"  {OUT_DIR}/metadata.joblib")
print(f"  {OUT_DIR}/metadata.json")

# --------------------------------------------------------------------------- #
# 8. Diagnostic plots (saved as PNGs for the project report)
# --------------------------------------------------------------------------- #
print("\nGenerating diagnostic plots...")

plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.35, s=14, edgecolor="none")
plt.plot([0, 100], [0, 100], "r--", linewidth=1)
plt.xlabel("Actual Percentile"); plt.ylabel("Predicted Percentile")
plt.title(f"Actual vs Predicted   (R² = {r2:.3f})")
plt.tight_layout(); plt.savefig(os.path.join(PLOTS_DIR, "actual_vs_predicted.png"), dpi=120); plt.close()

residuals = y_test - y_pred
plt.figure(figsize=(6, 4))
sns.histplot(residuals, kde=True, bins=40)
plt.title("Residual Distribution"); plt.xlabel("Residual (Actual − Predicted)")
plt.tight_layout(); plt.savefig(os.path.join(PLOTS_DIR, "residuals.png"), dpi=120); plt.close()

bins = [0, 20, 40, 60, 80, 100]
labels = ["0-20", "20-40", "40-60", "60-80", "80-100"]
cm = pd.crosstab(pd.cut(y_test, bins=bins, labels=labels),
                 pd.cut(y_pred, bins=bins, labels=labels), normalize="index")
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, cmap="Blues", fmt=".2f", cbar=True)
plt.title("Percentile Bucket Confusion Heatmap")
plt.xlabel("Predicted bucket"); plt.ylabel("Actual bucket")
plt.tight_layout(); plt.savefig(os.path.join(PLOTS_DIR, "bucket_confusion.png"), dpi=120); plt.close()

# Feature importance via the RF component of the stack (most interpretable)
rf_inner   = stack.named_estimators_["rf"]
rf_model   = rf_inner.named_steps["m"]
feat_names = rf_inner.named_steps["pre"].get_feature_names_out()
fi = pd.Series(rf_model.feature_importances_, index=feat_names).sort_values(ascending=False).head(15)
plt.figure(figsize=(7, 6))
sns.barplot(x=fi.values, y=fi.index, color="#3b82f6")
plt.title("Top 15 Feature Importances (RandomForest component)")
plt.xlabel("Importance"); plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=120); plt.close()

print(f"  plots saved to {PLOTS_DIR}/")
print("\nDone.")

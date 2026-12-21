"""
Model Training & Evaluation Script for Student Performance Prediction System.

Loads `student_performance.csv`, preprocesses features, trains and compares
multiple Scikit-learn regression models, and saves the best model pipeline
(`model.joblib`) along with evaluation metrics (`metrics.json`).
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "hours_studied",
    "attendance_pct",
    "previous_score",
    "sleep_hours",
    "practice_tests_completed",
    "tutoring_sessions",
]
CATEGORICAL_FEATURES = [
    "extracurricular",
    "internet_access",
    "parental_support",
]
TARGET_COLUMN = "final_score"


def build_preprocessor() -> ColumnTransformer:
    """Create a preprocessing pipeline for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def train_and_evaluate(
    data_path: Path = Path("student_performance.csv"),
    model_path: Path = Path("model.joblib"),
    metrics_path: Path = Path("metrics.json"),
) -> dict:
    """Train candidate models, evaluate on test split, and persist best model."""
    df = pd.read_csv(data_path)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08, max_depth=3, random_state=42
        ),
    }

    results = {}
    best_name = None
    best_r2 = -np.inf
    best_pipeline = None
    best_preds = None

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("regressor", estimator)]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        results[name] = {
            "r2": round(r2, 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
        }

        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_pipeline = pipeline
            best_preds = preds

    joblib.dump(best_pipeline, model_path)

    # Extract feature importances / coefficients for interpretability
    preprocessor = best_pipeline.named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())
    regressor = best_pipeline.named_steps["regressor"]
    if hasattr(regressor, "feature_importances_"):
        importances = regressor.feature_importances_
    elif hasattr(regressor, "coef_"):
        importances = np.abs(regressor.coef_)
    else:
        importances = np.zeros(len(feature_names))

    feature_importance_list = [
        {"feature": fname.replace("num__", "").replace("cat__", ""), "importance": round(float(imp), 4)}
        for fname, imp in sorted(
            zip(feature_names, importances), key=lambda x: x[1], reverse=True
        )
    ]

    summary = {
        "best_model": best_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "models": results,
        "feature_importance": feature_importance_list,
        "test_actual": [round(float(v), 2) for v in y_test.tolist()],
        "test_predicted": [round(float(v), 2) for v in best_preds.tolist()],
    }

    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best Model: {best_name} (R2={results[best_name]['r2']}, MAE={results[best_name]['mae']})")
    return summary


if __name__ == "__main__":
    train_and_evaluate()

"""
Real Estate Price Prediction — Model Training Pipeline
--------------------------------------------------------
Loads the dataset, engineers features, trains and compares three models
(Linear Regression, Random Forest, XGBoost), and saves the best pipeline
(preprocessing + model) to disk for the API to serve.

Run: python ml_pipeline/train.py
"""
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("train")

DATA_PATH = "data/house_prices.csv"
MODEL_PATH = "backend/model.pkl"
METRICS_PATH = "docs/model_metrics.json"

NUMERIC_FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "floor", "amenities_score"]
CATEGORICAL_FEATURES = ["location", "property_type", "facing"]
TARGET = "price_inr"


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate(name, pipeline, X_test, y_test):
    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds) * 100
    r2 = r2_score(y_test, preds)
    logger.info(f"{name}: MAE=₹{mae:,.0f}  MAPE={mape:.2f}%  R²={r2:.3f}")
    return {"model": name, "mae": round(mae, 2), "mape_pct": round(mape, 2), "r2": round(r2, 4)}


def main():
    logger.info("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42),
    }

    results = []
    best_pipeline, best_name, best_r2 = None, None, -np.inf

    for name, model in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        start = time.time()
        pipe.fit(X_train, y_train)
        elapsed = time.time() - start
        metrics = evaluate(name, pipe, X_test, y_test)
        metrics["train_time_sec"] = round(elapsed, 2)
        results.append(metrics)

        if metrics["r2"] > best_r2:
            best_r2 = metrics["r2"]
            best_pipeline = pipe
            best_name = name

    logger.info(f"Best model: {best_name} (R²={best_r2:.3f})")

    joblib.dump(best_pipeline, MODEL_PATH)
    logger.info(f"Saved best pipeline to {MODEL_PATH}")

    with open(METRICS_PATH, "w") as f:
        json.dump({"best_model": best_name, "all_results": results}, f, indent=2)
    logger.info(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()

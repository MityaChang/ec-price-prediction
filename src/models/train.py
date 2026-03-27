import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from src.features.engineering import get_ml_features, FEATURE_COLUMNS, TARGET_COLUMN

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    print(f"\n--- {model_name} ---")
    print(f"  MAE   : ${mae:>12,.0f}   (avg dollar error)")
    print(f"  RMSE  : ${rmse:>12,.0f}   (penalises big errors)")
    print(f"  MAPE  : {mape:>11.2f}%   (avg % error)")
    print(f"  R²    : {r2:>12.4f}   (1.0 = perfect)")

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


def print_feature_importance(model, feature_cols):
    importance = model.feature_importances_
    feat_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importance
    }).sort_values("importance", ascending=False)

    print("\n--- XGBoost Feature Importance ---")
    for _, row in feat_df.iterrows():
        bar = "█" * int(row["importance"] * 50)
        print(f"  {row['feature']:<25} {bar} ({row['importance']:.4f})")

    return feat_df


def train():

    #  Load data
    print("Loading EC transaction data from Postgres...")
    df = get_ml_features()
    print(f"Total EC records loaded: {len(df)}")
    print(f"Date range: {df['contract_date_parsed'].min()} → {df['contract_date_parsed'].max()}")
    print(f"Price range: ${df['price'].min():,.0f} — ${df['price'].max():,.0f}")
    print(f"Avg price: ${df['price'].mean():,.0f}")

    if len(df) < 50:
        raise ValueError(
            f"Not enough data ({len(df)} records). "
            "Please run the data pipeline first: python -m src.data.pipeline"
        )

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # test split 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain size: {len(X_train)} records")
    print(f"Test size : {len(X_test)} records")

    #  Baseline Linear Regression
    print("\n\n========== BASELINE MODEL ==========")
    print("We train Linear Regression first.")
    print("This gives us a simple benchmark to beat.")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_metrics = evaluate_model(lr, X_test, y_test, "Linear Regression (Baseline)")

    
    print("\n\n========== MAIN MODEL: XGBoost ==========")
    print("XGBoost builds many trees, each fixing the previous one's mistakes.")
    print("This handles complex, non-linear patterns in EC prices.")

    xgb = XGBRegressor(
        n_estimators=300,       # number of trees
        max_depth=6,            # how deep each tree grows
        learning_rate=0.05,     # smaller = more careful learning
        subsample=0.8,          # use 80% of data per tree (reduces overfitting)
        colsample_bytree=0.8,   # use 80% of features per tree
        min_child_weight=5,     # min samples in a leaf (prevents overfitting)
        random_state=42,
        n_jobs=-1,              # use all CPU cores
        early_stopping_rounds=20,
        eval_metric="mae"
    )

    xgb.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    xgb_metrics = evaluate_model(xgb, X_test, y_test, "XGBoost")

    print("\n\n========== COMPARISON ==========")
    improvement = (lr_metrics["MAE"] - xgb_metrics["MAE"]) / lr_metrics["MAE"] * 100
    print(f"  Linear Regression MAE : ${lr_metrics['MAE']:>12,.0f}")
    print(f"  XGBoost MAE           : ${xgb_metrics['MAE']:>12,.0f}")
    print(f"  Improvement           : {improvement:.1f}% better")

    if improvement > 0:
        print("\n  XGBoost wins. We will use XGBoost.")
    else:
        print("\n  Linear Regression was better this time.")

    feat_importance = print_feature_importance(xgb, FEATURE_COLUMNS)

    model_path = os.path.join(MODEL_DIR, "xgboost_model.joblib")
    joblib.dump(xgb, model_path)
    print(f"\nModel saved: {model_path}")

    metadata = {
        "model_name": "XGBoost",
        "model_version": "1.0",
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "metrics": {
            "MAE": round(xgb_metrics["MAE"], 2),
            "RMSE": round(xgb_metrics["RMSE"], 2),
            "R2": round(xgb_metrics["R2"], 4),
            "MAPE": round(xgb_metrics["MAPE"], 2),
        },
        "baseline_metrics": {
            "MAE": round(lr_metrics["MAE"], 2),
            "RMSE": round(lr_metrics["RMSE"], 2),
            "R2": round(lr_metrics["R2"], 4),
        },
        "improvement_vs_baseline_pct": round(improvement, 2),
        "xgb_params": {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        "feature_importance": dict(zip(
            feat_importance["feature"].tolist(),
            feat_importance["importance"].round(4).tolist()
        )),
    }

    metadata_path = os.path.join(MODEL_DIR, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved: {metadata_path}")

    joblib.dump(metadata, os.path.join(MODEL_DIR, "model_metadata.joblib"))

    print("\n========== TRAINING COMPLETE ==========")
    print(f"Final model: XGBoost")
    print(f"MAE  : ${xgb_metrics['MAE']:,.0f}")
    print(f"MAPE : {xgb_metrics['MAPE']:.2f}%")
    print(f"R²   : {xgb_metrics['R2']:.4f}")

    return xgb, xgb_metrics, metadata


def predict_price(features_dict):
    model_path = os.path.join(MODEL_DIR, "xgboost_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model not found. Please train first: python -m src.models.train"
        )

    model = joblib.load(model_path)
    df = pd.DataFrame([features_dict])

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing feature: {col}")

    prediction = model.predict(df[FEATURE_COLUMNS])
    return float(prediction[0])


if __name__ == "__main__":
    model, metrics, metadata = train()

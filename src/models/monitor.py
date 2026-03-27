import os
import json
import logging
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sqlalchemy import text
from src.data.database import get_engine
from src.features.engineering import create_features, FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")

# Thresholds 
THRESHOLDS = {
    "mae_pct_increase": 0.15,    # alert if MAE is 15% worse than baseline
    "mape_max": 15.0,            # alert if MAPE exceeds 15%
    "r2_min": 0.70,              # alert if R² drops below 0.70
    "psi_drift": 0.20,           # alert if PSI > 0.20 (significant drift)
}


def load_recent_transactions(days=30):
    engine = get_engine()
    cutoff = datetime.now() - timedelta(days=days)

    query = """
        SELECT
            t.price,
            t.area,
            t.floor_range,
            t.district,
            t.tenure,
            t.type_of_sale,
            t.contract_date_parsed,
            p.market_segment
        FROM transactions t
        JOIN projects p ON t.project_id = p.id
        WHERE t.property_type = 'Executive Condominium'
          AND t.contract_date_parsed >= :cutoff
        ORDER BY t.contract_date_parsed DESC
    """
    df = pd.read_sql(query, engine, params={"cutoff": cutoff.date()})
    logger.info(f"Loaded {len(df)} recent EC transactions (last {days} days)")
    return df


def load_training_data():
    engine = get_engine()
    query = """
        SELECT
            t.price,
            t.area,
            t.floor_range,
            t.district,
            t.tenure,
            t.type_of_sale,
            t.contract_date_parsed,
            p.market_segment
        FROM transactions t
        JOIN projects p ON t.project_id = p.id
        WHERE t.property_type = 'Executive Condominium'
    """
    return pd.read_sql(query, engine)


def compute_accuracy_metrics(y_actual, y_predicted):
    y_actual = np.array(y_actual, dtype=float)
    y_predicted = np.array(y_predicted, dtype=float)

    mae = float(np.mean(np.abs(y_predicted - y_actual)))
    rmse = float(np.sqrt(np.mean((y_predicted - y_actual) ** 2)))
    mape = float(np.mean(np.abs((y_actual - y_predicted) / y_actual)) * 100)

    ss_res = np.sum((y_actual - y_predicted) ** 2)
    ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
    r2 = float(1 - (ss_res / ss_tot)) if ss_tot != 0 else 0.0

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def compute_psi(baseline_series, current_series, bins=10):
    baseline = pd.Series(baseline_series).dropna()
    current = pd.Series(current_series).dropna()

    breakpoints = np.linspace(
        min(baseline.min(), current.min()),
        max(baseline.max(), current.max()),
        bins + 1
    )

    baseline_counts = np.histogram(baseline, bins=breakpoints)[0]
    current_counts = np.histogram(current, bins=breakpoints)[0]

    # Avoid division by zero
    baseline_pct = (baseline_counts + 0.0001) / len(baseline)
    current_pct = (current_counts + 0.0001) / len(current)

    psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))
    return float(psi)


def load_baseline_metrics():
    metadata_path = os.path.join(MODEL_DIR, "model_metadata.json")
    if not os.path.exists(metadata_path):
        metadata_path = os.path.join(MODEL_DIR, "model_metadata.joblib")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError("No model metadata found. Train the model first.")
        meta = joblib.load(metadata_path)
    else:
        with open(metadata_path) as f:
            meta = json.load(f)

    return meta.get("metrics", {})


def save_metric_history(engine, metrics, drift_scores, alerts):
    with engine.connect() as conn:
        # Create table if it doesn't exist
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS metric_history (
                id            SERIAL PRIMARY KEY,
                week_start    DATE,
                mae           NUMERIC,
                rmse          NUMERIC,
                mape          NUMERIC,
                r2            NUMERIC,
                sample_count  INTEGER,
                drift_alert   BOOLEAN DEFAULT FALSE,
                alerts        TEXT,
                created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))

        week_start = (datetime.now() - timedelta(days=datetime.now().weekday())).date()

        conn.execute(text("""
            INSERT INTO metric_history
                (week_start, mae, rmse, mape, r2, sample_count, drift_alert, alerts)
            VALUES
                (:week, :mae, :rmse, :mape, :r2, :count, :drift, :alerts)
        """), {
            "week": week_start,
            "mae": round(metrics["MAE"], 2),
            "rmse": round(metrics["RMSE"], 2),
            "mape": round(metrics["MAPE"], 2),
            "r2": round(metrics["R2"], 4),
            "count": metrics.get("sample_count", 0),
            "drift": len(alerts) > 0,
            "alerts": "; ".join(alerts) if alerts else "None",
        })
        conn.commit()


def run_monitoring():
    logger.info("=" * 50)
    logger.info("Starting weekly model monitoring...")
    logger.info("=" * 50)

    # Load model
    model_path = os.path.join(MODEL_DIR, "xgboost_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model not found. Run: python -m src.models.train")
    model = joblib.load(model_path)

    baseline = load_baseline_metrics()
    logger.info(f"Baseline MAE: ${baseline.get('MAE', 0):,.0f}")
    logger.info(f"Baseline MAPE: {baseline.get('MAPE', 0):.2f}%")

    # Load recent transactions
    recent_df = load_recent_transactions(days=30)

    if len(recent_df) < 10:
        logger.warning(f"Only {len(recent_df)} recent records. Not enough to monitor.")
        return {"status": "insufficient_data", "count": len(recent_df)}

    recent_features = create_features(recent_df)
    recent_features = recent_features.dropna(subset=FEATURE_COLUMNS + ["price"])

    if len(recent_features) < 10:
        logger.warning("Not enough usable records after feature engineering.")
        return {"status": "insufficient_data"}

    X_recent = recent_features[FEATURE_COLUMNS]
    y_actual = recent_features["price"].values
    y_predicted = model.predict(X_recent)

    metrics = compute_accuracy_metrics(y_actual, y_predicted)
    metrics["sample_count"] = len(recent_features)

    logger.info("\n--- Current Metrics ---")
    logger.info(f"  MAE   : ${metrics['MAE']:>12,.0f}")
    logger.info(f"  RMSE  : ${metrics['RMSE']:>12,.0f}")
    logger.info(f"  MAPE  : {metrics['MAPE']:>12.2f}%")
    logger.info(f"  R²    : {metrics['R2']:>12.4f}")
    logger.info(f"  Count : {metrics['sample_count']} records")

    train_df = load_training_data()
    train_features = create_features(train_df).dropna(subset=FEATURE_COLUMNS)

    drift_features = ["area", "district_num", "property_age"]
    drift_scores = {}

    logger.info("\n--- Data Drift (PSI) ---")
    for feat in drift_features:
        if feat in recent_features.columns and feat in train_features.columns:
            psi = compute_psi(train_features[feat], recent_features[feat])
            drift_scores[feat] = psi
            status = "OK" if psi < 0.1 else ("Monitor" if psi < 0.2 else "DRIFT!")
            logger.info(f"  {feat:<20} PSI = {psi:.4f}  [{status}]")

    alerts = []

    baseline_mae = baseline.get("MAE", 0)
    if baseline_mae > 0:
        mae_increase = (metrics["MAE"] - baseline_mae) / baseline_mae
        if mae_increase > THRESHOLDS["mae_pct_increase"]:
            msg = (
                f"MAE degraded by {mae_increase*100:.1f}%. "
                f"Current: ${metrics['MAE']:,.0f}, Baseline: ${baseline_mae:,.0f}"
            )
            alerts.append(msg)
            logger.warning(f"  ALERT: {msg}")

    if metrics["MAPE"] > THRESHOLDS["mape_max"]:
        msg = f"MAPE {metrics['MAPE']:.1f}% exceeds threshold {THRESHOLDS['mape_max']}%"
        alerts.append(msg)
        logger.warning(f"  ALERT: {msg}")

    if metrics["R2"] < THRESHOLDS["r2_min"]:
        msg = f"R² {metrics['R2']:.4f} dropped below minimum {THRESHOLDS['r2_min']}"
        alerts.append(msg)
        logger.warning(f"  ALERT: {msg}")

    for feat, psi in drift_scores.items():
        if psi > THRESHOLDS["psi_drift"]:
            msg = f"Significant drift in '{feat}' (PSI={psi:.4f})"
            alerts.append(msg)
            logger.warning(f"  ALERT: {msg}")

    # Save to dnb
    engine = get_engine()
    save_metric_history(engine, metrics, drift_scores, alerts)
    logger.info("\nMetrics saved to metric_history table.")
    # Generated by AI
    logger.info("\n" + "=" * 50)
    if alerts:
        logger.warning(f"MONITORING COMPLETE — {len(alerts)} ALERT(S) RAISED")
        for a in alerts:
            logger.warning(f"{a}")
        logger.warning("Recommended action: Retrain the model.")
    else:
        logger.info("MONITORING COMPLETE — All metrics within acceptable range. ✓")
    logger.info("=" * 50)

    return {
        "status": "completed",
        "metrics": metrics,
        "drift_scores": drift_scores,
        "alerts": alerts,
        "retraining_recommended": len(alerts) > 0,
    }


if __name__ == "__main__":
    result = run_monitoring()

    if result.get("retraining_recommended"):
        print("\nRetraining is recommended. Run: python -m src.models.train")
    else:
        print("\n✓ Model is healthy. No action needed.")

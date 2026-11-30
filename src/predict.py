import joblib
import pandas as pd
from .config import MODEL_DIR, PROCESSED_DIR
from .features import add_features, FEATURES

def latest_prediction(road, hours_ahead=1):
    data_path = PROCESSED_DIR / "shiraz_simulated_traffic.csv"
    model_path = MODEL_DIR / f"traffic_xgboost_{hours_ahead}h.joblib"
    if not data_path.exists() or not model_path.exists():
        raise FileNotFoundError("ابتدا مدل‌ها را آموزش دهید.")
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    part = df[df.road == road].sort_values("timestamp").copy()
    feat = add_features(part)
    if feat.empty:
        raise ValueError("داده کافی نیست.")
    row = feat.iloc[[-1]]
    model = joblib.load(model_path)
    value = float(model.predict(row[FEATURES])[0])
    input_time = pd.Timestamp(row.iloc[0].timestamp)
    forecast_time = input_time + pd.Timedelta(hours=hours_ahead)
    return max(0.0, min(100.0, value)), forecast_time, float(row.iloc[0].congestion_index)

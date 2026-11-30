import json, joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from .config import MODEL_DIR, PROCESSED_DIR
from .data import build_shiraz_dataset
from .features import add_features, FEATURES

HORIZONS = {1: 1, 3: 3, 6: 6}

def train():
    df, metadata = build_shiraz_dataset()
    data = add_features(df)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for hours, steps in HORIZONS.items():
        work = data.copy()
        grouped = work.groupby("road", sort=False)
        work["target"] = grouped["congestion_index"].shift(-steps)
        work["target_timestamp"] = grouped["timestamp"].shift(-steps)
        work = work.dropna(subset=FEATURES + ["target", "target_timestamp"])
        # One chronological cutoff for all roads; purge training labels that reach the test period.
        times = np.sort(work["timestamp"].unique())
        split = times[int(len(times) * 0.8)]
        tr = work[(work.timestamp < split) & (work.target_timestamp < split)]
        te = work[work.timestamp >= split]
        if tr.empty or te.empty:
            raise ValueError(f"Insufficient train/test rows for {hours}h horizon.")
        model = XGBRegressor(
            n_estimators=250, max_depth=5, learning_rate=0.04,
            subsample=0.9, colsample_bytree=0.9,
            objective="reg:squarederror", random_state=42, n_jobs=4
        )
        model.fit(tr[FEATURES], tr.target, verbose=False)
        pred = np.clip(model.predict(te[FEATURES]), 0, 100)
        baseline = np.clip(te["lag_1"].to_numpy(), 0, 100)
        metrics = {
            "horizon_hours": hours,
            "MAE": float(mean_absolute_error(te.target, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(te.target, pred))),
            "baseline_last_value_MAE": float(mean_absolute_error(te.target, baseline)),
            "baseline_last_value_RMSE": float(np.sqrt(mean_squared_error(te.target, baseline))),
            "test_rows": int(len(te)),
            "train_rows": int(len(tr)),
            "split_time": str(pd.Timestamp(split)),
            "test_start": str(pd.Timestamp(te.timestamp.min())),
            "test_end": str(pd.Timestamp(te.target_timestamp.max())),
            "data_source": metadata["reference_source"],
            "data_note": metadata["important_note"]
        }
        joblib.dump(model, MODEL_DIR / f"traffic_xgboost_{hours}h.joblib")
        out = te[["timestamp", "target_timestamp", "road", "target"]].copy()
        out["prediction"] = pred
        out["baseline_last_value"] = baseline
        out.to_csv(PROCESSED_DIR / f"test_predictions_{hours}h.csv", index=False)
        all_metrics[str(hours)] = metrics
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return all_metrics

if __name__ == "__main__":
    print(json.dumps(train(), ensure_ascii=False, indent=2))

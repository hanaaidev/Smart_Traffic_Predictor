"""Load supplied hourly counts and build a clearly labelled Shiraz scenario."""
import json
import numpy as np
import pandas as pd
from .config import RAW_DIR, PROCESSED_DIR, JUNCTION_TO_ROAD, ROADS, RANDOM_STATE

def _fallback():
    rng = np.random.default_rng(RANDOM_STATE)
    times = pd.date_range("2015-11-01", periods=24*180, freq="h")
    rows = []
    for j, road in JUNCTION_TO_ROAD.items():
        h = times.hour.to_numpy()
        peaks = 18*np.exp(-0.5*((h-8)/2)**2) + 24*np.exp(-0.5*((h-18)/2.5)**2)
        count = np.maximum(1, [35,22,28,18][j-1] + peaks + rng.normal(0,5,len(times))).round()
        rows.append(pd.DataFrame({"timestamp":times,"Junction":j,"road":road,"vehicle_count":count}))
    return pd.concat(rows, ignore_index=True), "Synthetic fallback (not uploaded data)"

def load_source():
    path = RAW_DIR / "traffic.csv"
    if not path.exists():
        return _fallback()
    df = pd.read_csv(path)
    required = {"DateTime", "Junction", "Vehicles"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    df["Junction"] = pd.to_numeric(df["Junction"], errors="coerce")
    df["Vehicles"] = pd.to_numeric(df["Vehicles"], errors="coerce")
    df = df.dropna(subset=["DateTime","Junction","Vehicles"]).copy()
    df["Junction"] = df["Junction"].astype(int)
    df = df[df["Junction"].isin(JUNCTION_TO_ROAD)].copy()
    df["road"] = df["Junction"].map(JUNCTION_TO_ROAD)
    df = df.rename(columns={"DateTime":"timestamp","Vehicles":"vehicle_count"})
    return df[["timestamp","Junction","road","vehicle_count"]].sort_values(["road","timestamp"]), \
        "User-supplied traffic.csv (hourly vehicle counts; anonymous junction IDs)"

def build_shiraz_dataset():
    df, source = load_source()
    q95 = df.groupby("Junction")["vehicle_count"].transform(lambda s: max(float(s.quantile(.95)),1.0))
    df["congestion_index"] = np.clip(df["vehicle_count"] / q95 * 100, 0, 100)
    df["source_type"] = source
    df = df.sort_values(["road","timestamp"]).reset_index(drop=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR/"shiraz_simulated_traffic.csv", index=False)
    metadata = {
        "reference_source": source, "records": int(len(df)), "roads": ROADS,
        "start": str(df.timestamp.min()), "end": str(df.timestamp.max()),
        "sampling": "hourly",
        "junction_mapping": {str(k):v for k,v in JUNCTION_TO_ROAD.items()},
        "important_note": "Anonymous junction IDs are assigned illustrative Shiraz road labels. This is scenario simulation, not verified Shiraz traffic data. Congestion index is a relative normalization of vehicle counts."
    }
    (PROCESSED_DIR/"data_metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    return df, metadata

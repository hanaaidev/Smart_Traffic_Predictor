import pandas as pd
from .config import JUNCTION_TO_ROAD
FEATURES = ["road_code","hour","dayofweek","is_weekend","lag_1","lag_2","lag_3","rolling_3","rolling_6"]

def add_features(df):
    x = df.sort_values(["road","timestamp"]).copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"])
    codes = {road:i for i,road in enumerate(JUNCTION_TO_ROAD.values())}
    x["road_code"] = x["road"].map(codes).fillna(-1).astype(int)
    x["hour"] = x.timestamp.dt.hour
    x["dayofweek"] = x.timestamp.dt.dayofweek
    x["is_weekend"] = (x.dayofweek >= 5).astype(int)
    g = x.groupby("road")["congestion_index"]
    for lag in (1,2,3):
        x[f"lag_{lag}"] = g.shift(lag)
    x["rolling_3"] = g.transform(lambda s:s.shift(1).rolling(3,min_periods=1).mean())
    x["rolling_6"] = g.transform(lambda s:s.shift(1).rolling(6,min_periods=1).mean())
    return x.dropna(subset=FEATURES+["congestion_index"])

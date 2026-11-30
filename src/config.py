from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
# Illustrative labels only; uploaded Junction IDs have no verified Shiraz coordinates.
JUNCTION_TO_ROAD = {
    1: "خیابان زند",
    2: "بلوار چمران",
    3: "بلوار معالی‌آباد",
    4: "بلوار عفیف‌آباد",
}
ROADS = list(JUNCTION_TO_ROAD.values())
RANDOM_STATE = 42

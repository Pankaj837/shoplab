"""One place for every folder and file location used by the project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("GP_DATA_DIR") or ROOT / "data")
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MODELS = Path(os.environ.get("GP_MODELS_DIR") or ROOT / "models")
DB_PATH = PROCESSED / "store.db"          # SQLite database of the store
STATE = Path(os.environ.get("GP_STATE_DIR") or PROCESSED)   # files written while serving (refunds, usage log)
RAW_XLSX = RAW / "online_retail_II.xlsx"  # UCI Online Retail II (CC BY 4.0)

REPORT_DIRS = {
    "storebrain": ROOT / "1-storebrain" / "reports",
    "reviewlens": ROOT / "2-reviewlens" / "reports",
    "shoppilot": ROOT / "3-shoppilot" / "reports",
    "shipit": ROOT / "4-shipit" / "reports",
}

for _d in (PROCESSED, MODELS, STATE, *REPORT_DIRS.values()):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:                      # read-only disk (for example in a cloud function)
        pass

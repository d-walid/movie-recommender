"""Loading of the raw MovieLens 32M files."""

from pathlib import Path

import pandas as pd

# Built from this file's location so it works from notebooks/, app/ or tests/.
RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# 32-bit types halve memory vs pandas 64-bit defaults, all values fit.
RATINGS_DTYPES = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32",
    "timestamp": "int32",
}


def load_ratings() ->pd.DataFrame:
    """Load ratings.csv with 32-bit types."""

    return pd.read_csv(RAW_DATA_DIR / "ratings.csv", dtype=RATINGS_DTYPES)

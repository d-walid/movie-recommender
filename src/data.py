"""Loading of the raw MovieLens 32M files."""

from pathlib import Path

import pandas as pd

# Built from this file's location so it works from notebooks/, app/ or tests/.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RATINGS_PARQUET_PATH = DATA_DIR / "processed" / "ratings.parquet"

# 32-bit types halve memory vs pandas 64-bit defaults, all values fit.
RATINGS_DTYPES = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32",
    "timestamp": "int32",
}


def load_ratings() -> pd.DataFrame:
    """Load ratings.csv with 32-bit types."""

    return pd.read_csv(RAW_DATA_DIR / "ratings.csv", dtype=RATINGS_DTYPES)


def filter_min_counts(
        ratings: pd.DataFrame,
        min_ratings_per_movie: int,
        min_ratings_per_user: int) -> pd.DataFrame:
    """Keep only movies and users with enough ratings. 
    Movies are filtered first, then users, in a single pass
    """

    movie_counts = ratings["movieId"].value_counts()
    kept_movies = movie_counts.index[movie_counts >= min_ratings_per_movie]
    filtered = ratings[ratings["movieId"].isin(kept_movies)]

    # Removing movies can push users below their threshold, hence the user filter applied second
    # The reverse effect (users removed, pushing movies below theirs) is small and checked in the notebook.
    user_counts = filtered["userId"].value_counts()
    kept_users = user_counts.index[user_counts >= min_ratings_per_user]

    return filtered[filtered["userId"].isin(kept_users)].reset_index(drop=True)


def load_processed_ratings() -> pd.DataFrame:
    """Load the ratings saved as Parquet by the exploration notebook.
    """
    return pd.read_parquet(RATINGS_PARQUET_PATH)
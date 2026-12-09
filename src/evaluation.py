"""Evaluation protocol shared by all recommenders."""

import pandas as pd

# Most recent ratings of each user hidden from the model.
N_TEST_RATINGS = 10

# Thresholds chosen in notebook 01, counted on training ratings only.
MIN_RATINGS_PER_MOVIE = 20
MIN_RATINGS_PER_USER = 1

# README rule: a movie rated 4 or higher is relevant.
RELEVANCE_THRESHOLD = 4.0


def split_last_n(
        ratings: pd.DataFrame, 
        n_test: int = N_TEST_RATINGS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings in time: the last `n_test` go to test.
    """

    # movieId breaks timestamp ties so the split is identical on every run.
    ratings = ratings.sort_values(["userId", "timestamp", "movieId"])

    # Position counted from the end: 0 is the user's most recent rating
    rank_from_last = ratings.groupby("userId").cumcount(ascending=False)
    is_test = rank_from_last < n_test

    return (
        ratings[~is_test].reset_index(drop=True),
        ratings[is_test].reset_index(drop=True),
    )
"""Tests for the evaluation protocol."""

import numpy as np
import pandas as pd

from src.evaluation import catalog_coverage, per_user_metrics, split_last_n


def make_ratings() -> pd.DataFrame:
    """Build unsorted ratings where user 2 rated all movies in the same second.
    """

    return pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2],
            "movieId": [30, 10, 20, 60, 40, 50],
            "rating": [5.0, 3.0, 4.0, 2.0, 1.0, 4.5],
            "timestamp": [300, 100, 200, 100, 100, 100]
        }
    )


def test_split_last_n_puts_most_recent_ratings_in_test() -> None:
    train, test = split_last_n(make_ratings(), n_test=2)

    # User 1: movie 10 is the oldest. User 2: timestamp tie, broken by movieId.
    assert train["movieId"].tolist() == [10, 40]
    assert test["movieId"].tolist() == [20, 30, 50, 60]


def test_split_last_n_does_not_modify_input() -> None:
    ratings = make_ratings()
    split_last_n(ratings, n_test=2)
    pd.testing.assert_frame_equal(ratings, make_ratings())


def test_per_user_metrics_counts_hits_per_user() -> None:
    recommendations = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2],
            "movieId": [10, 20, 30, 40]
        }
    )

    held_out = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 3],
            "movieId": [10, 50, 60, 30, 80],
            "rating": [4.0, 4.5, 2.0, 3.0, 5.0]
        }
    )

    metrics = per_user_metrics(recommendations, held_out, k=4)

    # User 1: one hit (movie 10, rated exactly 4.0) out of 2 relevant movies
    # User 2: no relevant movies, so not evaluated
    # User 3: one relevant movie but no recommendation, so 0 and not missing.
    assert metrics.index.tolist() == [1, 3]
    assert metrics["precision"].tolist() == [0.25, 0.0]
    assert metrics["recall"].tolist() == [0.5, 0.0]


def test_catalog_coverage_counts_each_catalog_movie_once() -> None:
    recommendations = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2],
            "movieId": [10, 20, 20, 99]
        }
    )
    catalog = np.array([10, 20, 30, 40])

    # Movie 20 is recommened twice but counce once; movie 99 is not in the catalog
    assert catalog_coverage(recommendations, catalog) == 0.5
"""Tests for the evaluation protocol."""

import pandas as pd

from src.evaluation import split_last_n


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
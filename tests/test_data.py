"""Tests for the data preparation functions."""

import pandas as pd

from src.data import filter_min_counts


def make_ratings() -> pd.DataFrame:
    """Build ratings where removing movie 30 pushes user 3 below the threshold."""
    return pd.DataFrame(
        {
            "userId": [1, 1, 2, 2, 3, 3],
            "movieId": [10, 20, 10, 20, 20, 30],
            "rating": [4.0, 3.0, 5.0, 2.0, 4.5, 1.0],
        }
    )


def test_filter_min_counts_removes_rare_movies_then_users() -> None:
    result = filter_min_counts(
        make_ratings(), min_ratings_per_movie=2, min_ratings_per_user=2
    )

    expected = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2],
            "movieId": [10, 20, 10, 20],
            "rating": [4.0, 3.0, 5.0, 2.0],
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_filter_min_counts_does_not_modify_input() -> None:
    ratings = make_ratings()
    filter_min_counts(ratings, min_ratings_per_movie=2, min_ratings_per_user=2)
    pd.testing.assert_frame_equal(ratings, make_ratings())

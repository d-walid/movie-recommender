"""Evaluation protocol shared by all recommenders."""

import numpy as np
import pandas as pd

# Most recent ratings of each user hidden from the model.
N_TEST_RATINGS = 10

# Thresholds counted on training ratings only. Movies: 20, chosen in notebook 01.
# Users: any training history; notebook 02 shows why 20 would drop 26% of users.
MIN_RATINGS_PER_MOVIE = 20
MIN_RATINGS_PER_USER = 1

# README rule: a movie rated 4 or higher is relevant.
RELEVANCE_THRESHOLD = 4.0

# README rule: 10 recommendations per user.
N_RECOMMENDATIONS = 10


def split_last_n(
    ratings: pd.DataFrame, n_test: int = N_TEST_RATINGS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings in time: the last `n_test` go to test."""

    # movieId breaks timestamp ties so the split is identical on every run.
    ratings = ratings.sort_values(["userId", "timestamp", "movieId"])

    # Position counted from the end: 0 is the user's most recent rating
    rank_from_last = ratings.groupby("userId").cumcount(ascending=False)
    is_test = rank_from_last < n_test

    return (
        ratings[~is_test].reset_index(drop=True),
        ratings[is_test].reset_index(drop=True),
    )


def per_user_metrics(
    recommendations: pd.DataFrame,
    held_out: pd.DataFrame,
    k: int = N_RECOMMENDATIONS,
) -> pd.DataFrame:
    """Compute precision@k and recall@k for each evaluated user.

    Parameters
    ----------
    recommendations : pd.DataFrame
        One row per recommended movie (``userId``, ``movieId``), at most k per user.
    held_out : pd.DataFrame
        Validation or test ratings (``userId``, ``movieId``, ``rating``),
    k : int
        Number of recommendations per user.

    Returns
    ----------
    pd.DataFrame
        One row per user with at least one relevant held-out movie, indexed by
        ``userId``: ``n_relevant``,
        ``n_hits``, ``precision``, ``recall``
    """

    # A model returning more than k movies would get an unfair advantage.
    assert recommendations.groupby("userId").size().max() <= k

    relevant = held_out.loc[
        held_out["rating"] >= RELEVANCE_THRESHOLD, ["userId", "movieId"]
    ]

    # Recall is undefined without relevant movies: these users are not evaluated.
    n_relevant = relevant.groupby("userId").size().rename("n_relevant")

    # A hit is a recommended movie that the user then rated as relevant.
    hits = recommendations.merge(relevant, on=["userId", "movieId"])
    n_hits = hits.groupby("userId").size().rename("n_hits")

    # Users with relevant movies but no hit get 0, not a missing value.
    metrics = n_relevant.to_frame().join(n_hits).fillna({"n_hits": 0})

    # Divided by k, not by the list length: returning fewer movies is penalized.
    metrics["precision"] = metrics["n_hits"] / k
    metrics["recall"] = metrics["n_hits"] / metrics["n_relevant"]

    return metrics


def catalog_coverage(recommendations: pd.DataFrame, catalog: np.ndarray) -> float:
    """Share of the catalog recommended to at least one user."""

    # Only catalog movies count, so coverage can never exceed 100%.
    recommended = recommendations.loc[
        recommendations["movieId"].isin(catalog), "movieId"
    ]
    return recommended.nunique() / len(catalog)


def evaluate(
    recommendations: pd.DataFrame,
    held_out: pd.DataFrame,
    catalog: np.ndarray,
    k: int = N_RECOMMENDATIONS,
) -> dict[str, float]:
    """Score recommendations with the project metrics, the same way for every model."""

    metrics = per_user_metrics(recommendations, held_out, k)
    return {
        "precision_at_k": metrics["precision"].mean(),
        "recall_at_k": metrics["recall"].mean(),
        "coverage": catalog_coverage(recommendations, catalog),
        # Reported so that two scores are only compared on the same users.
        "n_evaluated_users": len(metrics),
    }

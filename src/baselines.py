"""Non-personalized baseline recommenders."""

import numpy as np
import pandas as pd

from src.evaluation import N_RECOMMENDATIONS

RANDOM_STATE = 42

# Random draws per user before removing seen movies and duplicates
# 5x the list size leaves enough unseen movies even for very active users.
N_RANDOM_CANDIDATES = 5 * N_RECOMMENDATIONS


def recommend_random(
    train: pd.DataFrame,
    catalog: np.ndarray,
    k: int = N_RECOMMENDATIONS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Recommend k random catalog movies that each user has not rated in train."""

    rng = np.random.default_rng(random_state)
    users = train["userId"].unique()

    # One draw for all users at once instead of a Python loop over 195k users.
    candidates = pd.DataFrame(
        {
            "userId": np.repeat(users, N_RANDOM_CANDIDATES),
            "movieId": rng.choice(catalog, size=len(users) * N_RANDOM_CANDIDATES),
        }
    ).drop_duplicates()

    # Seen movies cannot be held-out hits: recommending them wastes slots.
    candidates = candidates.merge(
        train[["userId", "movieId"]],
        on=["userId", "movieId"],
        how="left",
        indicator=True,
    )
    unseen = candidates[candidates["_merge"] == "left_only"]

    # Draws are in random order, so the first k unseen movies are a random sample.
    first_k = unseen.groupby("userId").cumcount() < k
    return unseen.loc[first_k, ["userId", "movieId"]].reset_index(drop=True)

# Movie Recommender

End-to-end movie recommendation project on MovieLens 32M, from data exploration to an interactive app.

## Question
Which approach best recommends to a user the movies they will rate positively next?

## Evaluation rules

These rules were fixed before training any model, so that no model choice can influence how models are judged.

- **Relevant movie**: a movie the user rated 4 or higher
- **Recommendations**: 10 movies per year
- **Precision@10**: share of the 10 recommended movies that are relevant.
- **Recall@10**: share of the user's relevant movies that appear in the 10 recommendations.
- **Catalog coverage**: share of the catalog that appears in at least one recommendation list.
- **Computation time**: training and recommendation time.

## Data

[MovieLens 32%](https://grouplens.org/datasets/movielens/32m/) by GroupLens: 32 million ratings (0.5 to 5 stars) from 200,948 users on 87,585 movies, collected between 1995 and 2023.

The data is not included in this repository. Download it from the link above and unzip the files into `data/raw/`.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

This project is not endorsed by the University of Minnesota or the GroupLens Research Group.
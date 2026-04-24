"""
src/models/svd_model.py — SVD matrix factorization using the Surprise library.
"""
import pickle
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import cross_validate, train_test_split
import pandas as pd


def load_surprise_dataset(ratings_df: pd.DataFrame):
    reader = Reader(rating_scale=(1, 5))
    return Dataset.load_from_df(ratings_df[["user_id", "movie_id", "rating"]], reader)


def train_svd(ratings_df: pd.DataFrame, n_factors: int = 100, n_epochs: int = 20,
              lr_all: float = 0.005, reg_all: float = 0.02) -> SVD:
    data = load_surprise_dataset(ratings_df)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    model = SVD(n_factors=n_factors, n_epochs=n_epochs, lr_all=lr_all, reg_all=reg_all, verbose=True)
    model.fit(trainset)

    predictions = model.test(testset)
    rmse = accuracy.rmse(predictions)
    print(f"SVD Test RMSE: {rmse:.4f}")
    return model


def save_model(model: SVD, path: str = "models/svd_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {path}")


def load_model(path: str = "models/svd_model.pkl") -> SVD:
    with open(path, "rb") as f:
        return pickle.load(f)


def get_top_n_recommendations(model: SVD, user_id: int, all_movie_ids: list,
                               rated_movie_ids: set, n: int = 10) -> list:
    """Generate top-N movie recommendations for a user."""
    unrated = [mid for mid in all_movie_ids if mid not in rated_movie_ids]
    predictions = [(mid, model.predict(user_id, mid).est) for mid in unrated]
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:n]

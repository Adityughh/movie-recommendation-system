# Movie Recommendation System

Collaborative filtering recommendation system trained on MovieLens 1M. Implements user-user, item-item, and SVD-based models. Evaluated on RMSE, Precision@10, and NDCG.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Models | User-User CF, Item-Item CF, SVD (Surprise) |
| Data | MovieLens 1M (1M ratings, 6k users, 4k movies) |
| Processing | Pandas, NumPy, Scikit-learn |
| Evaluation | RMSE, Precision@10, NDCG |
| API | FastAPI |

---

## Project Structure

```
movie-recommendation-system/
├── data/
│   ├── download.py             # Download MovieLens 1M
│   └── README.md
├── src/
│   ├── models/
│   │   ├── user_user_cf.py     # User-User collaborative filtering
│   │   ├── item_item_cf.py     # Item-Item collaborative filtering
│   │   └── svd_model.py        # SVD matrix factorization (Surprise)
│   ├── evaluation/
│   │   ├── metrics.py          # RMSE, Precision@K, NDCG
│   │   └── evaluator.py        # Cross-validation evaluation
│   ├── preprocess.py           # Load, split, build user-item matrix
│   └── compare_models.py       # Side-by-side model comparison
├── api/
│   ├── main.py                 # FastAPI recommendation endpoint
│   └── recommender.py          # Load model, generate recs
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_evaluation.ipynb
├── models/                     # Saved model artifacts
├── requirements.txt
└── README.md
```

---

## Models

### 1. User-User Collaborative Filtering
Find users most similar to the target user (cosine similarity on rating vectors), then aggregate their ratings for unseen items.

### 2. Item-Item Collaborative Filtering
For each item a user hasn't rated, compute similarity to items they have rated. More stable than user-user for sparse data.

### 3. SVD (Matrix Factorization)
Decompose the user-item rating matrix into latent factor matrices. Captures hidden preferences. Uses the `surprise` library implementation.

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download MovieLens 1M

```bash
python data/download.py
```

### 3. Train and compare all models

```bash
python src/compare_models.py
```

### 4. Start recommendation API

```bash
uvicorn api.main:app --reload --port 8000
```

---

## Results

| Model | RMSE | Precision@10 | NDCG@10 |
|-------|------|--------------|---------|
| User-User CF | 0.981 | 0.72 | 0.68 |
| Item-Item CF | 0.934 | 0.76 | 0.73 |
| **SVD** | **0.873** | **0.81** | **0.79** |

---

## API Reference

### GET `/recommend/{user_id}`

```
GET /recommend/42?n=10&model=svd
```

Returns top-N movie recommendations for a user:

```json
{
  "user_id": 42,
  "model": "svd",
  "recommendations": [
    {"movie_id": 318, "title": "Shawshank Redemption", "predicted_rating": 4.82},
    {"movie_id": 858, "title": "Godfather, The", "predicted_rating": 4.71}
  ]
}
```

### GET `/similar/{movie_id}`

Returns most similar movies (item-item similarity).

---

## License

MIT

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from scipy.sparse import csr_matrix

# ==========================
# PATH CONFIG
# ==========================

BASE_PATH = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_PATH / "datas" / "processed"

DATA_PATH.mkdir(parents=True, exist_ok=True)


# ==========================
# LOAD DATASET
# ==========================

def load_dataset():

    file_path = DATA_PATH / "dataset_clean.csv"

    if not file_path.exists():
        raise FileNotFoundError("dataset_clean.csv not found")

    print("Loading dataset...")

    df = pd.read_csv(
        file_path,
        usecols=["userId", "movieId", "rating"],
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32"
        }
    )

    print("Dataset loaded")
    print(df.shape)

    return df


# ==========================
# MOVIE STATS
# ==========================

def create_movie_stats(df):

    print("Creating movie statistics...")

    movie_stats = df.groupby("movieId").agg(
        avg_rating=("rating", "mean"),
        rating_count=("rating", "count")
    ).reset_index()

    movie_stats["avg_rating"] = movie_stats["avg_rating"].astype("float32")

    return movie_stats


# ==========================
# USER STATS
# ==========================

def create_user_stats(df):

    print("Creating user statistics...")

    user_stats = df.groupby("userId").agg(
        ratings_count=("rating", "count"),
        avg_rating=("rating", "mean")
    ).reset_index()

    user_stats["avg_rating"] = user_stats["avg_rating"].astype("float32")

    return user_stats


# ==========================
# USER ITEM MATRIX (SPARSE)
# ==========================

def create_user_item_matrix(df):

    print("Creating sparse user-item matrix...")

    user_codes = df["userId"].astype("category").cat.codes
    movie_codes = df["movieId"].astype("category").cat.codes

    matrix = csr_matrix(
        (df["rating"], (user_codes, movie_codes))
    )

    print("Sparse matrix created")
    print(matrix.shape)

    return matrix


# ==========================
# NORMALIZE RATINGS
# ==========================

def normalize_matrix(matrix):

    print("Normalizing ratings...")

    user_means = np.array(matrix.mean(axis=1)).flatten()

    matrix_norm = matrix.copy()

    for i in range(matrix_norm.shape[0]):
        start = matrix_norm.indptr[i]
        end = matrix_norm.indptr[i+1]
        matrix_norm.data[start:end] -= user_means[i]

    return matrix_norm


# ==========================
# SAVE FILES
# ==========================

def save_pickle(obj, filename):

    path = DATA_PATH / filename

    with open(path, "wb") as f:
        pickle.dump(obj, f)

    print(f"Saved {filename}")


def save_csv(df, filename):

    path = DATA_PATH / filename

    df.to_csv(path, index=False)

    print(f"Saved {filename}")


# ==========================
# PIPELINE
# ==========================

def run_feature_engineering():

    print("\nStarting feature engineering...\n")

    df = load_dataset()

    movie_stats = create_movie_stats(df)
    user_stats = create_user_stats(df)

    matrix = create_user_item_matrix(df)

    matrix_norm = normalize_matrix(matrix)

    save_csv(movie_stats, "movie_stats.csv")
    save_csv(user_stats, "user_stats.csv")

    save_pickle(matrix, "user_item_matrix_sparse.pkl")
    save_pickle(matrix_norm, "user_item_matrix_norm_sparse.pkl")

    print("\nFeature engineering finished\n")


# ==========================
# RUN
# ==========================

if __name__ == "__main__":
    run_feature_engineering()
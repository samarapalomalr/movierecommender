import pandas as pd
from pathlib import Path

# -----------------------------
# PATHS
# -----------------------------

RAW_PATH = Path("datas/processed")
OUTPUT_PATH = Path("datas/processed")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------

def load_data():

    ratings_path = RAW_PATH / "ratings_raw.csv"
    movies_path = RAW_PATH / "movies_raw.csv"

    if not ratings_path.exists():
        raise FileNotFoundError(f"{ratings_path} not found")

    if not movies_path.exists():
        raise FileNotFoundError(f"{movies_path} not found")

    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)

    print("Datasets loaded")

    return ratings, movies


# -----------------------------
# CLEAN RATINGS
# -----------------------------

def clean_ratings(ratings):

    print("Cleaning ratings...")

    ratings = ratings.drop_duplicates()

    # converter timestamp de forma segura
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], errors="coerce")

    # remover linhas onde timestamp não foi convertido
    ratings = ratings.dropna(subset=["timestamp"])

    # manter apenas ratings válidos
    ratings = ratings[(ratings["rating"] >= 0.5) & (ratings["rating"] <= 5)]

    print(f"Ratings cleaned: {ratings.shape}")

    return ratings


# -----------------------------
# CLEAN MOVIES
# -----------------------------

def clean_movies(movies):

    print("Cleaning movies...")

    movies = movies.drop_duplicates()

    # separar gêneros
    movies["genres"] = movies["genres"].str.split("|")

    print(f"Movies cleaned: {movies.shape}")

    return movies


# -----------------------------
# MERGE DATASETS
# -----------------------------

def merge_data(ratings, movies):

    print("Merging datasets...")

    df = ratings.merge(movies, on="movieId", how="left")

    print(f"Merged dataset shape: {df.shape}")

    return df


# -----------------------------
# SAVE DATA
# -----------------------------

def save_processed_data(df):

    output_file = OUTPUT_PATH / "dataset_clean.csv"

    df.to_csv(output_file, index=False)

    print(f"Processed dataset saved: {output_file}")


# -----------------------------
# PREPROCESSING PIPELINE
# -----------------------------

def run_preprocessing():

    print("Starting preprocessing...")

    ratings, movies = load_data()

    ratings = clean_ratings(ratings)
    movies = clean_movies(movies)

    dataset = merge_data(ratings, movies)

    save_processed_data(dataset)

    print("Preprocessing completed")


if __name__ == "__main__":
    run_preprocessing()
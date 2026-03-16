import pandas as pd
from pathlib import Path

# -----------------------------
# PATHS
# -----------------------------

RAW_PATH = Path("datas/raw")
PROCESSED_PATH = Path("datas/processed")

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

# -----------------------------
# DATA INGESTION
# -----------------------------

def load_ratings():

    path = RAW_PATH / "rating.csv"

    if not path.exists():
        raise FileNotFoundError(f"{path} not found")

    df = pd.read_csv(path)

    print(f"Ratings loaded: {df.shape}")

    return df


def load_movies():

    path = RAW_PATH / "movie.csv"

    if not path.exists():
        raise FileNotFoundError(f"{path} not found")

    df = pd.read_csv(path)

    print(f"Movies loaded: {df.shape}")

    return df


def load_tags():

    path = RAW_PATH / "tag.csv"

    if not path.exists():
        print("Tags file not found, skipping...")
        return None

    df = pd.read_csv(path)

    print(f"Tags loaded: {df.shape}")

    return df


# -----------------------------
# SAVE DATASET
# -----------------------------

def save_dataset(df, filename):

    output_path = PROCESSED_PATH / filename

    df.to_csv(output_path, index=False)

    print(f"Dataset saved: {output_path}")


# -----------------------------
# MAIN INGESTION PIPELINE
# -----------------------------

def run_ingestion():

    print("Starting data ingestion...")

    ratings = load_ratings()
    movies = load_movies()
    tags = load_tags()

    save_dataset(ratings, "ratings_raw.csv")
    save_dataset(movies, "movies_raw.csv")

    if tags is not None:
        save_dataset(tags, "tags_raw.csv")

    print("Data ingestion completed")


if __name__ == "__main__":
    run_ingestion()
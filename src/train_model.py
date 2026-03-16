import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

# ==============================
# PATH CONFIG
# ==============================
BASE_PATH = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_PATH / "datas/processed"
MODEL_PATH = BASE_PATH / "models"
MODEL_PATH.mkdir(exist_ok=True)

# ==============================
# LOAD DATA
# ==============================
ratings = pd.read_csv(DATA_PATH / "ratings_raw.csv")

# ------------------------------
# FILTRAR USUÁRIOS E FILMES ATIVOS
# ------------------------------
MIN_USER_RATINGS = 10
MIN_MOVIE_RATINGS = 5

active_users = ratings["userId"].value_counts()[ratings["userId"].value_counts() >= MIN_USER_RATINGS].index
active_movies = ratings["movieId"].value_counts()[ratings["movieId"].value_counts() >= MIN_MOVIE_RATINGS].index

ratings = ratings[ratings["userId"].isin(active_users) & ratings["movieId"].isin(active_movies)]

# ------------------------------
# AMOSTRAGEM OPCIONAL
# ------------------------------
N_USERS_SAMPLE = 5000
unique_users = ratings["userId"].unique()
if len(unique_users) > N_USERS_SAMPLE:
    sampled_users = np.random.choice(unique_users, N_USERS_SAMPLE, replace=False)
    ratings = ratings[ratings["userId"].isin(sampled_users)]

print("Filtered dataset:", ratings.shape)

# ------------------------------
# CRIAR MATRIZ USUÁRIO-ITEM ESPECIAL SPARSE
# ------------------------------
user_ids = ratings["userId"].unique()
movie_ids = ratings["movieId"].unique()

user_map = {uid: i for i, uid in enumerate(user_ids)}
movie_map = {mid: i for i, mid in enumerate(movie_ids)}

rows = ratings["userId"].map(user_map)
cols = ratings["movieId"].map(movie_map)
data = ratings["rating"].values

user_item_sparse = csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(movie_ids)))

# ==============================
# TREINAR MODELO KNN USER-BASED
# ==============================
model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=20)
model.fit(user_item_sparse)

# ==============================
# SALVAR MODELO
# ==============================
with open(MODEL_PATH / "user_similarity_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open(MODEL_PATH / "user_item_matrix_sparse.pkl", "wb") as f:
    pickle.dump(user_item_sparse, f)

with open(MODEL_PATH / "user_map.pkl", "wb") as f:
    pickle.dump(user_map, f)

with open(MODEL_PATH / "movie_map.pkl", "wb") as f:
    pickle.dump(movie_map, f)

print("Training complete. Model and matrices saved.")
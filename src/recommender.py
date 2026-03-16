import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# ==============================
# PATHS
# ==============================
BASE_PATH = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_PATH / "models"
RAW_PATH = BASE_PATH / "datas" / "raw"

# ==============================
# LOAD DATA
# ==============================
def load_model():
    path = MODEL_PATH / "user_similarity_model.pkl"
    with open(path, "rb") as f:
        model = pickle.load(f)
    print("Model loaded")
    return model

def load_matrix():
    path = MODEL_PATH / "user_item_matrix_sparse.pkl"
    with open(path, "rb") as f:
        matrix = pickle.load(f)
    print("User-item matrix loaded:", matrix.shape)
    return matrix

def load_user_map():
    path = MODEL_PATH / "user_map.pkl"
    with open(path, "rb") as f:
        user_map = pickle.load(f)
    print("User map loaded:", len(user_map), "users")
    return user_map

def load_movies():
    path = RAW_PATH / "movie.csv"
    movies = pd.read_csv(path)
    return movies

# ==============================
# RECOMMEND MOVIES
# ==============================
def recommend_movies(user_id, n_recommendations=10):
    """
    Retorna recomendações para o user_id informado.
    Se user_id não existir, seleciona aleatoriamente um usuário válido.
    """
    model = load_model()
    matrix = load_matrix()
    movies = load_movies()
    user_map = load_user_map()  # userId -> índice
    reverse_map = {v: k for k, v in user_map.items()}

    # Verificar se user_id existe
    if user_id not in user_map:
        valid_users = list(user_map.keys())
        user_id = np.random.choice(valid_users)
        print(f"User not found, using random valid user: {user_id}")

    user_idx = user_map[user_id]
    user_vector = matrix[user_idx]

    # Encontrar usuários similares
    distances, indices = model.kneighbors(user_vector, n_neighbors=20)
    similar_users = indices.flatten()[1:]  # ignorar o próprio usuário

    # Média das avaliações dos usuários similares
    similar_ratings = matrix[similar_users].mean(axis=0)
    similar_ratings = pd.Series(np.array(similar_ratings).flatten())

    # Filmes que o usuário ainda não viu
    user_ratings = np.array(user_vector.todense()).flatten()
    movies_not_seen = similar_ratings[user_ratings == 0]

    # Top N recomendações
    recommendations = movies_not_seen.sort_values(ascending=False).head(n_recommendations)
    recommended_movies = movies[movies["movieId"].isin(recommendations.index)]

    return recommended_movies[["movieId", "title", "genres"]]

# ==============================
# TESTE RÁPIDO
# ==============================
if __name__ == "__main__":
    recs = recommend_movies(user_id=1, n_recommendations=5)
    print("\nRecommended movies for User 1:\n")
    print(recs)
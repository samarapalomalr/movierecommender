import pandas as pd
import numpy as np
from pathlib import Path
from recommender import recommend_movies
from tqdm import tqdm

# ==============================
# PATHS
# ==============================
BASE_PATH = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_PATH / "datas/raw"

ratings = pd.read_csv(DATA_PATH / "rating.csv")

# ==============================
# CONFIG
# ==============================
K = 10
MIN_USER_RATINGS = 20
N_USERS_SAMPLE = 500
TEST_RATIO = 0.2
RANDOM_STATE = 42

# ------------------------------
# FILTRAR USUÁRIOS ATIVOS
# ------------------------------
user_counts = ratings["userId"].value_counts()
active_users = user_counts[user_counts >= MIN_USER_RATINGS].index
ratings = ratings[ratings["userId"].isin(active_users)]

# ------------------------------
# AMOSTRAGEM
# ------------------------------
sample_users = np.random.choice(ratings["userId"].unique(), size=N_USERS_SAMPLE, replace=False)
ratings = ratings[ratings["userId"].isin(sample_users)]

# ------------------------------
# SPLIT TRAIN/TEST POR USUÁRIO
# ------------------------------
def train_test_split_by_user(df, test_ratio=0.2):
    train_rows, test_rows = [], []
    for user, user_data in df.groupby("userId"):
        user_data = user_data.sample(frac=1, random_state=RANDOM_STATE)
        n_test = max(1, int(len(user_data) * test_ratio))
        test_rows.append(user_data.iloc[:n_test])
        train_rows.append(user_data.iloc[n_test:])
    return pd.concat(train_rows), pd.concat(test_rows)

train_df, test_df = train_test_split_by_user(ratings, TEST_RATIO)

# ==============================
# METRICAS
# ==============================
def precision_at_k(recommended, relevant, k):
    recommended = recommended[:k]
    hits = len(set(recommended) & set(relevant))
    return hits / k

def recall_at_k(recommended, relevant, k):
    recommended = recommended[:k]
    hits = len(set(recommended) & set(relevant))
    if len(relevant) == 0: return 0
    return hits / len(relevant)

# ==============================
# AVALIACAO
# ==============================
precision_scores, recall_scores = [], []
users = test_df["userId"].unique()

for user in tqdm(users):
    relevant_movies = test_df[test_df["userId"] == user]["movieId"].tolist()
    if len(relevant_movies) < 1: continue
    try:
        recs = recommend_movies(user_id=user, n_recommendations=K)
        if recs is None or recs.empty: continue
        recommended_ids = recs["movieId"].tolist()
    except: 
        continue
    precision_scores.append(precision_at_k(recommended_ids, relevant_movies, K))
    recall_scores.append(recall_at_k(recommended_ids, relevant_movies, K))

# ==============================
# RESULTADOS
# ==============================
precision_mean = np.mean(precision_scores)
recall_mean = np.mean(recall_scores)

results = pd.DataFrame({
    "Precision@K": [precision_mean],
    "Recall@K": [recall_mean]
})

results_path = BASE_PATH / "evaluation_results.csv"
results.to_csv(results_path, index=False)

print("Evaluation Results:")
print(results)
print("Results saved to:", results_path)
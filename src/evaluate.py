"""
Avaliação offline dos modelos.

Para cada usuário, 20% das avaliações (sorteadas) ficam escondidas como teste.
Os modelos são treinados só com os 80% restantes e geram um top-10. Um acerto
é um filme do teste que o usuário avaliou com nota >= 4.

Métricas (média por usuário):
- Precision@10: fração do top-10 que o usuário realmente curtiu
- Recall@10:    fração dos filmes curtidos que apareceram no top-10
- NDCG@10:      como o Precision, mas valoriza acertos no topo da lista
- HitRate@10:   % de usuários com pelo menos um acerto
- Cobertura:    % do catálogo que aparece em alguma recomendação

Uso:  python src/evaluate.py
Gera: evaluation_results.csv (lido pela aba "Avaliação" do app)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import BASE_PATH, carregar_dados  # noqa: E402
from recommender import MovieRecommender  # noqa: E402

K = 10
TESTE = 0.2
NOTA_RELEVANTE = 4.0
MIN_AVALIACOES = 10
SEED = 42


def dividir_por_usuario(ratings: pd.DataFrame, frac: float = TESTE, seed: int = SEED):
    rng = np.random.default_rng(seed)
    ativos = ratings.groupby("userId")["movieId"].transform("size") >= MIN_AVALIACOES
    sorteio = rng.random(len(ratings))
    # garante que todo usuário fique com 80% no treino
    rank = pd.Series(sorteio, index=ratings.index).groupby(ratings["userId"]).rank(pct=True)
    teste = ativos & (rank <= frac)
    return ratings[~teste], ratings[teste]


def metricas(recomendados: list, relevantes: set, k: int = K):
    rec = recomendados[:k]
    acertos = [1 if m in relevantes else 0 for m in rec]
    n_hits = sum(acertos)
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(acertos))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevantes), k)))
    return {
        "Precision@10": n_hits / k,
        "Recall@10": n_hits / len(relevantes),
        "NDCG@10": dcg / idcg if idcg else 0.0,
        "HitRate@10": float(n_hits > 0),
    }


def avaliar(ratings: pd.DataFrame, movies: pd.DataFrame, salvar: bool = True) -> pd.DataFrame:
    treino, teste = dividir_por_usuario(ratings)
    print(f"Treino: {len(treino):,} · Teste: {len(teste):,}")
    t0 = time.time()
    modelo = MovieRecommender().fit(treino, movies)
    print(f"Modelo treinado em {time.time() - t0:.1f}s")

    relevantes = (teste[teste["rating"] >= NOTA_RELEVANTE]
                  .groupby("userId")["movieId"].apply(set))
    usuarios = [u for u in relevantes.index if u in modelo.u_idx]

    estrategias = {
        "Popularidade (baseline)": lambda u: modelo.populares(K, excluir_usuario=u),
        "User-KNN": lambda u: modelo.recomendar_para_usuario(u, K, explicar=False),
        "Item-KNN": lambda u: modelo.recomendar_item_knn_usuario(u, K),
    }

    linhas = []
    for nome, recomendar in estrategias.items():
        resultados, catalogo = [], set()
        for u in usuarios:
            ids = recomendar(u)["movieId"].tolist()
            catalogo.update(ids)
            resultados.append(metricas(ids, relevantes[u]))
        media = pd.DataFrame(resultados).mean()
        media["Cobertura"] = len(catalogo) / len(modelo.movie_ids)
        media["Modelo"] = nome
        linhas.append(media)
        print(f"  {nome:<24} P@10={media['Precision@10']:.3f}  NDCG@10={media['NDCG@10']:.3f}")

    res = pd.DataFrame(linhas)[["Modelo", "Precision@10", "Recall@10", "NDCG@10",
                                "HitRate@10", "Cobertura"]].round(4)
    res.attrs["usuarios"] = len(usuarios)
    if salvar:
        res.to_csv(BASE_PATH / "evaluation_results.csv", index=False)
        print(f"Resultados salvos em {BASE_PATH / 'evaluation_results.csv'}")
    return res


if __name__ == "__main__":
    r, m = carregar_dados()
    print(avaliar(r, m).to_string(index=False))

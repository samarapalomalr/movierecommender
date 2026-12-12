"""Testes do recomendador com um mini-dataset sintético (roda sem internet).

    python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import _extrair_ano, _limpar_titulo  # noqa: E402
from evaluate import metricas  # noqa: E402
from recommender import MovieRecommender  # noqa: E402


@pytest.fixture(scope="module")
def dados():
    """Dois grupos de gosto: fãs de ficção (filmes 1-20) e fãs de romance (21-40)."""
    rng = np.random.default_rng(0)
    movies = pd.DataFrame({
        "movieId": np.arange(1, 41) * 10,  # ids NÃO sequenciais, de propósito
        "title": [f"Filme {i} ({1980 + i})" for i in range(1, 41)],
    })
    movies["clean_title"] = movies["title"].map(_limpar_titulo)
    movies["year"] = movies["title"].map(_extrair_ano).astype("Int64")
    movies["genres"] = [["Sci-Fi"] if i <= 20 else ["Romance"] for i in range(1, 41)]
    movies["tmdbId"] = np.nan

    linhas = []
    for u in range(1, 61):
        fa_ficcao = u <= 30
        vistos = rng.choice(np.arange(1, 41), size=24, replace=False)
        for i in vistos:
            gosta = (i <= 20) == fa_ficcao
            nota = rng.choice([4.0, 4.5, 5.0]) if gosta else rng.choice([1.0, 1.5, 2.0])
            linhas.append((u, i * 10, nota))
    ratings = pd.DataFrame(linhas, columns=["userId", "movieId", "rating"])
    stats = ratings.groupby("movieId")["rating"].agg(n_ratings="count", avg_rating="mean")
    movies = movies.merge(stats, on="movieId").set_index("movieId", drop=False)
    return ratings, movies


@pytest.fixture(scope="module")
def modelo(dados):
    return MovieRecommender(k_usuarios=10, k_filmes=10, min_avaliacoes_filme=3).fit(*dados)


def generos(df):
    return {g for gs in df["genres"] for g in gs}


def test_recomenda_genero_do_grupo(modelo):
    assert generos(modelo.recomendar_para_usuario(1, 5)) == {"Sci-Fi"}
    assert generos(modelo.recomendar_para_usuario(60, 5)) == {"Romance"}


def test_ids_retornados_sao_movieIds_reais(modelo, dados):
    # bug da versão antiga: índice de coluna da matriz era tratado como movieId
    recs = modelo.recomendar_para_usuario(1, 5)
    assert set(recs["movieId"]) <= set(dados[1]["movieId"])
    assert all(m % 10 == 0 for m in recs["movieId"])


def test_nao_recomenda_filme_ja_visto(modelo, dados):
    ratings = dados[0]
    vistos = set(ratings[ratings.userId == 1].movieId)
    assert not vistos & set(modelo.recomendar_para_usuario(1, 10)["movieId"])


def test_filmes_parecidos_mesmo_grupo(modelo):
    assert generos(modelo.filmes_parecidos(10, 5)) == {"Sci-Fi"}


def test_cold_start_por_notas(modelo):
    recs = modelo.recomendar_por_notas({210: 5.0, 220: 4.5, 230: 5.0}, 5)
    assert generos(recs) == {"Romance"}
    assert not {210, 220, 230} & set(recs["movieId"])


def test_filtros(modelo):
    recs = modelo.populares(10, generos=["Romance"], anos=(2005, 2020))
    assert generos(recs) == {"Romance"}
    assert recs["year"].between(2005, 2020).all()


def test_titulos():
    assert _limpar_titulo("Matrix, The (1999)") == "The Matrix"
    assert _limpar_titulo("Toy Story (1995)") == "Toy Story"
    assert _extrair_ano("Toy Story (1995)") == 1995


def test_metricas():
    m = metricas([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], {1, 99})
    assert m["Precision@10"] == pytest.approx(0.1)
    assert m["Recall@10"] == pytest.approx(0.5)
    assert m["HitRate@10"] == 1.0
    assert 0 < m["NDCG@10"] <= 1

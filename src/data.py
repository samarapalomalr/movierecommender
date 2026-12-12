"""
Carregamento dos dados do MovieLens.

Na primeira execução, o dataset "ml-latest-small" (≈1 MB, 100 mil avaliações,
610 usuários, 9.7 mil filmes) é baixado automaticamente do GroupLens e salvo em
datas/ml-latest-small/. Nas próximas, ele é lido direto do disco.
"""
from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE_PATH = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_PATH / "datas"
DATASET_DIR = DATA_DIR / "ml-latest-small"
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

ARQUIVOS = ("ratings.csv", "movies.csv", "links.csv")


def baixar_dataset(destino: Path = DATASET_DIR, url: str = DATASET_URL) -> Path:
    """Baixa e extrai o MovieLens small, se ainda não existir."""
    if all((destino / f).exists() for f in ARQUIVOS):
        return destino

    print(f"Baixando MovieLens de {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            conteudo = resp.read()
    except Exception as e:  # sem internet, firewall etc.
        raise RuntimeError(
            "Não foi possível baixar o MovieLens automaticamente.\n"
            f"Baixe manualmente {url} e extraia a pasta 'ml-latest-small' dentro de '{DATA_DIR}'.\n"
            f"Erro original: {e}"
        ) from e

    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(conteudo)) as z:
        for nome in z.namelist():
            arquivo = Path(nome).name
            if arquivo in ARQUIVOS + ("tags.csv", "README.txt"):
                (destino / arquivo).write_bytes(z.read(nome))
    print(f"Dataset salvo em {destino}")
    return destino


def _extrair_ano(titulo: str):
    m = re.search(r"\((\d{4})\)\s*$", str(titulo))
    return int(m.group(1)) if m else None


def _limpar_titulo(titulo: str) -> str:
    """'Matrix, The (1999)' -> 'The Matrix'."""
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", str(titulo)).strip()
    m = re.match(r"^(.*?), (The|A|An|Les|La|Le|L'|O|Il|El|Das|Der|Die)( \(.*\))?$", t)
    if not m:
        return t
    artigo = m.group(2) if m.group(2).endswith("'") else m.group(2) + " "
    return f"{artigo}{m.group(1)}{m.group(3) or ''}"


def carregar_dados(pasta: Path | None = None):
    """Retorna (ratings, movies) já tratados.

    movies tem as colunas: movieId, title, clean_title, year, genres (lista),
    tmdbId, n_ratings, avg_rating.
    """
    pasta = Path(pasta) if pasta else baixar_dataset()

    ratings = pd.read_csv(
        pasta / "ratings.csv",
        usecols=["userId", "movieId", "rating", "timestamp"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    ).drop_duplicates(subset=["userId", "movieId"], keep="last")

    movies = pd.read_csv(pasta / "movies.csv")
    links_path = pasta / "links.csv"
    if links_path.exists():
        links = pd.read_csv(links_path, usecols=["movieId", "tmdbId"])
        movies = movies.merge(links, on="movieId", how="left")
    else:
        movies["tmdbId"] = pd.NA

    movies["year"] = movies["title"].map(_extrair_ano).astype("Int64")
    movies["clean_title"] = movies["title"].map(_limpar_titulo)
    movies["genres"] = movies["genres"].fillna("").map(
        lambda g: [] if g in ("", "(no genres listed)") else g.split("|")
    )

    stats = ratings.groupby("movieId")["rating"].agg(n_ratings="count", avg_rating="mean")
    movies = movies.merge(stats, on="movieId", how="left")
    movies["n_ratings"] = movies["n_ratings"].fillna(0).astype(int)
    movies["avg_rating"] = movies["avg_rating"].astype(float)

    return ratings, movies.set_index("movieId", drop=False)


if __name__ == "__main__":
    r, m = carregar_dados()
    print(f"{len(r):,} avaliações · {r.userId.nunique()} usuários · {len(m):,} filmes")

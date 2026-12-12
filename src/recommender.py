"""
Motor de recomendação por filtragem colaborativa (KNN).

- User-KNN: encontra os usuários com gosto mais parecido (similaridade de cosseno
  sobre as notas centralizadas pela média de cada usuário) e prevê a nota que você
  daria a cada filme a partir das notas deles.
- Item-KNN: calcula quais filmes são parecidos entre si (adjusted cosine) e usa
  isso para "filmes parecidos", para explicar recomendações ("porque você curtiu X")
  e para recomendar a quem acabou de chegar (cold start).
- Popularidade: média bayesiana (estilo IMDb), usada como linha de base.

As similaridades recebem "shrinkage": pares com poucas avaliações em comum
são penalizados, o que evita que dois usuários que só viram 1 filme igual
pareçam idênticos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def _topk_similaridades(X: sparse.csr_matrix, B: sparse.csr_matrix, k: int,
                        shrinkage: float, min_comum: int, bloco: int = 512):
    """Para cada linha de X, os k vizinhos mais similares (cosseno com shrinkage).

    X: linhas já centralizadas; B: versão binária (quem avaliou o quê).
    Retorna uma matriz esparsa (n x n) só com os top-k de cada linha.
    """
    n = X.shape[0]
    normas = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    normas[normas == 0] = 1.0
    Xn = sparse.diags(1.0 / normas) @ X
    XnT, BT = Xn.T.tocsr(), B.T.tocsr()

    linhas, colunas, valores = [], [], []
    for ini in range(0, n, bloco):
        fim = min(ini + bloco, n)
        sim = (Xn[ini:fim] @ XnT).toarray()
        comum = (B[ini:fim] @ BT).toarray()
        sim *= comum / (comum + shrinkage)
        sim[comum < min_comum] = 0.0
        sim[np.arange(fim - ini), np.arange(ini, fim)] = 0.0  # sem auto-similaridade
        kk = min(k, n - 1)
        if kk <= 0:
            continue
        idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        val = np.take_along_axis(sim, idx, axis=1)
        mask = val > 0
        r = np.repeat(np.arange(ini, fim), kk).reshape(-1, kk)
        linhas.append(r[mask]); colunas.append(idx[mask]); valores.append(val[mask])

    if not linhas:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    return sparse.csr_matrix(
        (np.concatenate(valores).astype(np.float32),
         (np.concatenate(linhas), np.concatenate(colunas))),
        shape=(n, n),
    )


class MovieRecommender:
    def __init__(self, k_usuarios: int = 30, k_filmes: int = 40, shrinkage: float = 10.0,
                 min_avaliacoes_filme: int = 5, min_vizinhos: int = 2):
        self.k_usuarios = k_usuarios
        self.k_filmes = k_filmes
        self.shrinkage = shrinkage
        self.min_avaliacoes_filme = min_avaliacoes_filme
        self.min_vizinhos = min_vizinhos

    # ------------------------------------------------------------------ treino
    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame) -> "MovieRecommender":
        self.movies = movies
        self.user_ids = np.sort(ratings["userId"].unique())
        self.movie_ids = np.sort(ratings["movieId"].unique())
        self.u_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.m_idx = {m: i for i, m in enumerate(self.movie_ids)}

        lin = ratings["userId"].map(self.u_idx).to_numpy()
        col = ratings["movieId"].map(self.m_idx).to_numpy()
        notas = ratings["rating"].to_numpy(dtype=np.float32)
        shape = (len(self.user_ids), len(self.movie_ids))

        self.R = sparse.csr_matrix((notas, (lin, col)), shape=shape)
        self.B = sparse.csr_matrix((np.ones_like(notas), (lin, col)), shape=shape)
        cont = np.diff(self.R.indptr)
        self.medias = np.asarray(self.R.sum(axis=1)).ravel() / np.maximum(cont, 1)
        self.media_global = float(notas.mean())

        # notas centralizadas pela média do usuário
        self.Rc = self.R.copy()
        self.Rc.data -= np.repeat(self.medias, cont).astype(np.float32)

        # --- user-KNN
        self.sim_usuarios = _topk_similaridades(
            self.Rc, self.B, self.k_usuarios, self.shrinkage, min_comum=3)

        # --- item-KNN (adjusted cosine), só filmes com avaliações suficientes
        pop = np.asarray(self.B.sum(axis=0)).ravel()
        validos = pop >= self.min_avaliacoes_filme
        Ic = self.Rc.T.tocsr()
        Ib = self.B.T.tocsr()
        filtro = sparse.diags(validos.astype(np.float32))
        self.sim_filmes = _topk_similaridades(
            (filtro @ Ic).tocsr(), (filtro @ Ib).tocsr(),
            self.k_filmes, self.shrinkage, min_comum=3)
        self.popularidade = pop
        return self

    # ------------------------------------------------------------- utilidades
    def _tabela(self, ids, extras: dict) -> pd.DataFrame:
        df = self.movies.loc[ids, ["movieId", "clean_title", "title", "year", "genres",
                                    "tmdbId", "n_ratings", "avg_rating"]].copy()
        for nome, valores in extras.items():
            df[nome] = valores
        return df.reset_index(drop=True)

    def _filtrar(self, cand: np.ndarray, generos=None, anos=None) -> np.ndarray:
        """Aplica filtros de gênero e ano sobre índices de filmes."""
        if not generos and not anos:
            return cand
        ids = self.movie_ids[cand]
        info = self.movies.loc[ids]
        ok = np.ones(len(cand), dtype=bool)
        if generos:
            g = set(generos)
            ok &= info["genres"].map(lambda gs: bool(g & set(gs))).to_numpy()
        if anos:
            y = info["year"].astype("float").to_numpy()
            ok &= (y >= anos[0]) & (y <= anos[1])
        return cand[ok]

    def generos_disponiveis(self):
        return sorted({g for gs in self.movies["genres"] for g in gs})

    # --------------------------------------------------- recomendações user-KNN
    def recomendar_para_usuario(self, user_id: int, n: int = 10, generos=None, anos=None,
                                explicar: bool = True) -> pd.DataFrame:
        if user_id not in self.u_idx:
            raise KeyError(f"Usuário {user_id} não existe no dataset")
        u = self.u_idx[user_id]
        viz = self.sim_usuarios[u]
        s, vs = viz.data, viz.indices
        if len(vs) == 0:
            return self.populares(n, generos, anos, excluir_usuario=user_id)

        num = s @ self.Rc[vs]
        den = np.abs(s) @ self.B[vs]
        suporte = np.ones(len(vs)) @ self.B[vs]
        num, den, suporte = (np.asarray(x).ravel() for x in (num, den, suporte))

        # o termo +1 no denominador puxa para a média do usuário quando
        # poucos vizinhos viram o filme (previsão mais conservadora)
        score = self.medias[u] + num / (den + 1.0)
        prev = score.copy()
        score[suporte < self.min_vizinhos] = -np.inf
        score[self.R[u].indices] = -np.inf  # já assistidos

        cand = np.where(np.isfinite(score))[0]
        cand = self._filtrar(cand, generos, anos)
        top = cand[np.argsort(-score[cand])[:n]]

        df = self._tabela(self.movie_ids[top], {
            "nota_prevista": np.clip(prev[top], 0.5, 5.0).round(1),
            "vizinhos": suporte[top].astype(int),
        })
        df["match"] = ((df["nota_prevista"] - 0.5) / 4.5 * 100).round().astype(int)
        df.attrs["total_vizinhos"] = len(vs)
        if explicar:
            df["porque"] = [self._explicacao(u, i) for i in top]
        return df

    def _explicacao(self, u: int, item: int):
        """Filme que o usuário curtiu e que mais se parece com o recomendado."""
        linha = self.R[u]
        gostou = linha.indices[linha.data >= max(4.0, self.medias[u])]
        if len(gostou) == 0:
            return None
        sims = self.sim_filmes[item, gostou].toarray().ravel()
        if sims.max() <= 0:
            return None
        return self.movies.loc[self.movie_ids[gostou[sims.argmax()]], "clean_title"]

    # --------------------------------------------------- recomendações item-KNN
    def recomendar_por_notas(self, notas: dict, n: int = 10, generos=None, anos=None) -> pd.DataFrame:
        """Recomenda a partir de notas informadas na hora {movieId: nota} (cold start)."""
        notas = {m: r for m, r in notas.items() if m in self.m_idx}
        if not notas:
            return self.populares(n, generos, anos)
        idx = np.array([self.m_idx[m] for m in notas])
        valores = np.array(list(notas.values()), dtype=float)
        base = valores.mean() if len(valores) >= 3 else 3.0
        vetor = np.zeros(len(self.movie_ids)); vetor[idx] = valores - base
        indic = np.zeros(len(self.movie_ids)); indic[idx] = 1.0

        num = self.sim_filmes @ vetor
        den = abs(self.sim_filmes) @ indic
        score = np.where(den > 0, num / (den + 0.3), -np.inf)
        score[idx] = -np.inf
        # sinal fraco → prefere filmes também bem avaliados no geral
        score = score + 0.05 * np.nan_to_num(
            self.movies.loc[self.movie_ids, "avg_rating"].to_numpy(dtype=float), nan=3.0)

        cand = np.where(np.isfinite(score) & (den > 0))[0]
        cand = self._filtrar(cand, generos, anos)
        top = cand[np.argsort(-score[cand])[:n]]
        prev = np.clip(base + num[top] / (den[top] + 0.3), 0.5, 5.0).round(1)

        porque = []
        for i in top:
            sims = self.sim_filmes[i, idx].toarray().ravel() * (valores >= 3.5)
            porque.append(self.movies.loc[self.movie_ids[idx[sims.argmax()]], "clean_title"]
                          if sims.max() > 0 else None)
        df = self._tabela(self.movie_ids[top], {"nota_prevista": prev, "porque": porque})
        df["match"] = ((df["nota_prevista"] - 0.5) / 4.5 * 100).round().astype(int)
        return df

    def recomendar_item_knn_usuario(self, user_id: int, n: int = 10) -> pd.DataFrame:
        linha = self.R[self.u_idx[user_id]]
        notas = dict(zip(self.movie_ids[linha.indices], linha.data))
        return self.recomendar_por_notas(notas, n)

    # ------------------------------------------------------- filmes parecidos
    def filmes_parecidos(self, movie_id: int, n: int = 10) -> pd.DataFrame:
        if movie_id not in self.m_idx:
            return self._tabela([], {"similaridade": []})
        linha = self.sim_filmes[self.m_idx[movie_id]]
        ordem = np.argsort(-linha.data)[:n]
        idx = linha.indices[ordem]
        df = self._tabela(self.movie_ids[idx], {"similaridade": linha.data[ordem]})
        df["match"] = (df["similaridade"].clip(0, 1) * 100).round().astype(int)
        return df

    def filmes_com_vizinhos(self):
        """movieIds que têm filmes parecidos calculados (para o seletor)."""
        tem = np.diff(self.sim_filmes.indptr) > 0
        return self.movie_ids[tem]

    # ----------------------------------------------------------- popularidade
    def populares(self, n: int = 10, generos=None, anos=None, excluir_usuario=None) -> pd.DataFrame:
        m = self.movies.loc[self.movie_ids]
        v = m["n_ratings"].to_numpy(dtype=float)
        R = m["avg_rating"].to_numpy(dtype=float)
        minimo = np.percentile(v, 75)
        score = v / (v + minimo) * R + minimo / (v + minimo) * self.media_global
        if excluir_usuario is not None and excluir_usuario in self.u_idx:
            score[self.R[self.u_idx[excluir_usuario]].indices] = -np.inf
        cand = self._filtrar(np.where(np.isfinite(score))[0], generos, anos)
        top = cand[np.argsort(-score[cand])[:n]]
        df = self._tabela(self.movie_ids[top], {"nota_prevista": score[top].round(1)})
        df["match"] = ((df["nota_prevista"] - 0.5) / 4.5 * 100).round().astype(int)
        return df

    # ------------------------------------------------------- perfil do usuário
    def perfil(self, user_id: int) -> dict:
        u = self.u_idx[user_id]
        linha = self.R[u]
        ids = self.movie_ids[linha.indices]
        df = self._tabela(ids, {"nota": linha.data})
        df = df.sort_values(["nota", "n_ratings"], ascending=False)
        gostou = df[df["nota"] >= 4]
        generos = (gostou["genres"].explode().value_counts().head(8)
                   if len(gostou) else pd.Series(dtype=int))
        return {
            "n_avaliacoes": len(df),
            "media": float(self.medias[u]),
            "favoritos": df.head(6),
            "generos": generos,
            "n_vizinhos": int(self.sim_usuarios[u].nnz),
        }

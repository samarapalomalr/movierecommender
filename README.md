<h1 align="center">🎬 Movie Recommendation System</h1>

<p align="center">
  <b>Recomendação de filmes com filtragem colaborativa (KNN) sobre o MovieLens.</b><br/>
  Encontra pessoas com gosto parecido com o seu e descobre o que elas amaram e você ainda não viu.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
</p>

---

## ✨ O que o app faz

| Aba | O que mostra |
|---|---|
| 🎯 **Para um usuário** | Perfil do usuário (gêneros favoritos, filmes mais bem avaliados) e recomendações em cards com nota prevista, % de match e o motivo: *"Porque você curtiu X"* |
| ✨ **Monte seu gosto** | Você escolhe filmes e dá notas na hora e recebe recomendações, sem precisar ser um usuário do dataset (*cold start*) |
| 🔎 **Filmes parecidos** | Escolha um filme e veja os mais parecidos segundo quem assistiu |
| 📊 **Avaliação** | Métricas offline comparando User-KNN, Item-KNN e um baseline de popularidade |
| 🧠 **Como funciona** | O passo a passo do modelo |

Na barra lateral dá para filtrar por **gênero**, **ano de lançamento** e **quantidade** de filmes.

## 🧠 Como funciona

1. **Matriz usuário × filme esparsa** (SciPy CSR): quase todos os pares não têm nota.
2. **Notas centralizadas** pela média de cada usuário, para comparar quem é exigente com quem dá 5 para tudo.
3. **Similaridade de cosseno com *shrinkage***: dois usuários (ou filmes) com poucas avaliações em comum recebem similaridade menor.
4. **User-KNN**: os 30 usuários mais parecidos "votam" nos filmes que você não viu. A nota prevista é sua média mais a opinião ponderada deles.
5. **Item-KNN**: cada filme guarda seus 40 vizinhos mais parecidos. Isso alimenta "Filmes parecidos", "Monte seu gosto" e as explicações.
6. **Popularidade (baseline)**: média bayesiana no estilo IMDb, que serve de referência para as métricas.

## 📊 Avaliação

Para cada usuário, **20% das notas ficam escondidas**. O modelo treina com o restante e gera um top-10. Conta como acerto um filme escondido que o usuário avaliou com **nota ≥ 4**.

Métricas: **Precision@10**, **Recall@10**, **NDCG@10**, **HitRate@10** e **Cobertura do catálogo**.

Resultados no MovieLens ml-latest-small (100.836 avaliações, 610 usuários):

| Modelo | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | Cobertura |
|---|---|---|---|---|---|
| Popularidade (baseline) | 0,081 | 0,061 | 0,107 | 41,1% | 0,4% |
| **User-KNN** | **0,134** | **0,122** | **0,181** | **63,4%** | 3,9% |
| Item-KNN | 0,057 | 0,050 | 0,074 | 36,8% | **12,0%** |

- O **User-KNN** é o melhor em todas as métricas de acerto: **+66% de Precision@10** e **+70% de NDCG@10** sobre o baseline. Para **63%** dos usuários, pelo menos um filme do top-10 era um que ele realmente curtiu.
- O **Item-KNN** acerta menos, mas recomenda um pedaço **3× maior do catálogo**: é mais diverso e menos preso aos sucessos. Por isso ele é usado onde brilha: filmes parecidos, explicações e recomendações para quem acabou de chegar.
- Em relação à primeira versão deste projeto (Precision@10 = 0,0096), a correção do mapeamento entre colunas da matriz e `movieId` deixou a precisão **14× maior**.

```bash
python src/evaluate.py    # gera evaluation_results.csv (também dá para rodar pela aba 📊 do app)
```

## 🚀 Como rodar

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Na primeira execução, o app **baixa sozinho** o [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/) (≈1 MB, 100 mil avaliações de 610 usuários sobre 9,7 mil filmes) para a pasta `datas/` e treina o modelo em poucos segundos.

**Pôsteres (opcional):** com uma chave gratuita do [TMDB](https://www.themoviedb.org/settings/api), os cards mostram os pôsteres reais dos filmes:

```bash
export TMDB_API_KEY="sua_chave"   # ou crie .streamlit/secrets.toml com TMDB_API_KEY = "sua_chave"
```

**Testes:**

```bash
python -m pytest -q
```

## 📁 Estrutura

```
├── app/streamlit_app.py     # interface
├── src/
│   ├── data.py              # download e preparação do MovieLens
│   ├── recommender.py       # User-KNN, Item-KNN, popularidade, explicações
│   └── evaluate.py          # avaliação offline (Precision, Recall, NDCG...)
├── tests/                   # testes com dataset sintético
└── .streamlit/config.toml   # tema escuro
```

## 📚 Dados

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4. Dados fornecidos pelo [GroupLens](https://grouplens.org/).

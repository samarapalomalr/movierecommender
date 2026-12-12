"""
Movie Recommendation System · interface Streamlit

Rodar:  streamlit run app/streamlit_app.py
"""
import hashlib
import html
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_PATH / "src"))

from data import carregar_dados  # noqa: E402
from recommender import MovieRecommender  # noqa: E402

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")

# =====================================================================
# ESTILO
# =====================================================================
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero h1 {font-size: 2.4rem; margin: 0 0 .2rem 0;}
.hero p {color: #94A3B8; font-size: 1.05rem; margin: 0;}
.grade {display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 18px; margin-top: .6rem;}
.filme {background: #111827; border: 1px solid #1F2937; border-radius: 14px; overflow: hidden;
        transition: transform .15s ease, border-color .15s ease; position: relative;}
.filme:hover {transform: translateY(-4px); border-color: #38BDF8;}
.capa {aspect-ratio: 2/3; width: 100%; object-fit: cover; display: block;}
.capa-falsa {aspect-ratio: 2/3; display: flex; flex-direction: column; align-items: center;
             justify-content: center; gap: 10px; color: rgba(255,255,255,.75); font-size: .8rem;
             letter-spacing: .08em; text-transform: uppercase; font-weight: 600;}
.capa-falsa span {font-size: 3.4rem; filter: drop-shadow(0 6px 12px rgba(0,0,0,.35));}
.selo {position: absolute; top: 10px; right: 10px; background: rgba(11,17,32,.85); color: #38BDF8;
       font-weight: 700; font-size: .78rem; padding: 4px 9px; border-radius: 999px; border: 1px solid #38BDF8;}
.rank {position: absolute; top: 10px; left: 10px; background: rgba(11,17,32,.85); color: #E5E7EB;
       font-weight: 700; font-size: .78rem; padding: 4px 9px; border-radius: 999px;}
.info {padding: 10px 12px 12px;}
.titulo {font-weight: 700; color: #F1F5F9; font-size: .95rem; line-height: 1.25;}
.ano {color: #64748B; font-weight: 500;}
.chips {margin: 6px 0 4px;}
.chip {display: inline-block; font-size: .68rem; color: #CBD5E1; background: #1E293B;
       padding: 2px 7px; border-radius: 6px; margin: 0 4px 4px 0;}
.nota {color: #FBBF24; font-size: .85rem; font-weight: 600;}
.motivo {color: #94A3B8; font-size: .75rem; margin-top: 4px; line-height: 1.3;}
.motivo b {color: #CBD5E1;}
.barra {display: flex; align-items: center; gap: 8px; margin: 5px 0; font-size: .85rem; color: #CBD5E1;}
.barra .nome {width: 95px;}
.barra .trilho {flex: 1; background: #1E293B; border-radius: 6px; height: 10px; overflow: hidden;}
.barra .cheio {height: 100%; background: linear-gradient(90deg, #38BDF8, #818CF8); border-radius: 6px;}
.mini {display: flex; justify-content: space-between; font-size: .85rem; padding: 6px 0;
       border-bottom: 1px solid #1F2937; color: #CBD5E1;}
.mini .estrelas {color: #FBBF24; white-space: nowrap; margin-left: 8px;}
</style>
""", unsafe_allow_html=True)

EMOJI = {"Action": "💥", "Adventure": "🗺️", "Animation": "🎨", "Children": "🧸", "Comedy": "😂",
         "Crime": "🕵️", "Documentary": "🎥", "Drama": "🎭", "Fantasy": "🧙", "Film-Noir": "🌃",
         "Horror": "👻", "IMAX": "🎞️", "Musical": "🎵", "Mystery": "🔍", "Romance": "💖",
         "Sci-Fi": "🚀", "Thriller": "🔪", "War": "⚔️", "Western": "🤠"}
GENERO_PT = {"Action": "Ação", "Adventure": "Aventura", "Animation": "Animação", "Children": "Infantil",
             "Comedy": "Comédia", "Crime": "Crime", "Documentary": "Documentário", "Drama": "Drama",
             "Fantasy": "Fantasia", "Film-Noir": "Noir", "Horror": "Terror", "IMAX": "IMAX",
             "Musical": "Musical", "Mystery": "Mistério", "Romance": "Romance", "Sci-Fi": "Ficção científica",
             "Thriller": "Suspense", "War": "Guerra", "Western": "Faroeste"}


# =====================================================================
# DADOS E MODELO (carregados uma vez e mantidos em cache)
# =====================================================================
@st.cache_resource(show_spinner="Carregando MovieLens e treinando o modelo...")
def carregar_modelo():
    ratings, movies = carregar_dados()
    modelo = MovieRecommender().fit(ratings, movies)
    return ratings, movies, modelo


def chave_tmdb():
    chave = os.environ.get("TMDB_API_KEY")
    if chave:
        return chave
    try:
        return st.secrets.get("TMDB_API_KEY")
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def poster(tmdb_id, chave):
    """URL do pôster no TMDB (opcional: só funciona com TMDB_API_KEY)."""
    if not chave or pd.isna(tmdb_id):
        return None
    try:
        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}?api_key={chave}"
        with urllib.request.urlopen(url, timeout=4) as r:
            caminho = json.load(r).get("poster_path")
        return f"https://image.tmdb.org/t/p/w342{caminho}" if caminho else None
    except Exception:
        return None


def posters(df):
    chave = chave_tmdb()
    if not chave or df.empty:
        return [None] * len(df)
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(lambda t: poster(t, chave), df["tmdbId"]))


# =====================================================================
# COMPONENTES
# =====================================================================
def capa_falsa(titulo, generos):
    h = int(hashlib.md5(titulo.encode()).hexdigest()[:6], 16)
    c1, c2 = h % 360, (h // 360 + 40) % 360
    genero = generos[0] if generos else None
    emoji = EMOJI.get(genero, "🎬")
    nome = GENERO_PT.get(genero, "Filme")
    return (f'<div class="capa-falsa" style="background: linear-gradient(160deg, hsl({c1} 55% 38%),'
            f' hsl({c2} 60% 16%));"><span>{emoji}</span>{nome}</div>')


def estrelas(nota):
    cheias = int(round(nota))
    return "★" * cheias + "☆" * (5 - cheias)


def cards(df, modo="recomendacao"):
    if df.empty:
        st.info("Nenhum filme encontrado com esses filtros. Tente afrouxar os gêneros ou o período.")
        return
    urls = posters(df)
    blocos = []
    for i, (linha, url) in enumerate(zip(df.itertuples(index=False), urls), start=1):
        titulo = linha.clean_title
        ano = f' <span class="ano">({int(linha.year)})</span>' if pd.notna(linha.year) else ""
        capa = (f'<img class="capa" src="{html.escape(url)}" loading="lazy"/>' if url
                else capa_falsa(titulo, linha.genres))
        chips = "".join(f'<span class="chip">{GENERO_PT.get(g, g)}</span>' for g in linha.genres[:3])
        if modo == "parecido":
            rodape = f'<div class="nota">{linha.match}% parecido</div>'
            selo = ""
        else:
            rodape = f'<div class="nota">{estrelas(linha.nota_prevista)} {linha.nota_prevista:.1f}</div>'
            selo = f'<div class="selo">{linha.match}% match</div>'
        motivo = ""
        porque = getattr(linha, "porque", None)
        if isinstance(porque, str):
            motivo = f'<div class="motivo">Porque você curtiu <b>{html.escape(porque)}</b></div>'
        elif hasattr(linha, "vizinhos"):
            motivo = f'<div class="motivo">{linha.vizinhos} usuários parecidos assistiram</div>'
        blocos.append(f'<div class="filme">{capa}<div class="rank">#{i}</div>{selo}'
                      f'<div class="info"><div class="titulo">{html.escape(titulo)}{ano}</div>'
                      f'<div class="chips">{chips}</div>{rodape}{motivo}</div></div>')
    st.markdown(f'<div class="grade">{"".join(blocos)}</div>', unsafe_allow_html=True)


def barras(serie):
    if serie.empty:
        st.caption("Sem dados suficientes.")
        return
    maior = serie.max()
    linhas = "".join(
        f'<div class="barra"><div class="nome">{EMOJI.get(g, "")} {GENERO_PT.get(g, g)}</div>'
        f'<div class="trilho"><div class="cheio" style="width:{v / maior * 100:.0f}%"></div></div>'
        f'<div>{v}</div></div>' for g, v in serie.items())
    st.markdown(linhas, unsafe_allow_html=True)


def rotulo(movies, mid):
    m = movies.loc[mid]
    return f"{m.clean_title} ({int(m.year)})" if pd.notna(m.year) else m.clean_title


# =====================================================================
# CARREGAMENTO
# =====================================================================
try:
    ratings, movies, modelo = carregar_modelo()
except RuntimeError as e:
    st.error(str(e))
    st.stop()

anos_validos = movies["year"].dropna().astype(int)
ANO_MIN, ANO_MAX = int(anos_validos.min()), int(anos_validos.max())

# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.header("⚙️ Filtros")
    n = st.slider("Quantidade de filmes", 5, 30, 12)
    generos = st.multiselect("Gêneros", modelo.generos_disponiveis(),
                             format_func=lambda g: f"{EMOJI.get(g, '')} {GENERO_PT.get(g, g)}")
    anos = st.slider("Ano de lançamento", ANO_MIN, ANO_MAX, (ANO_MIN, ANO_MAX))
    filtro_anos = None if anos == (ANO_MIN, ANO_MAX) else anos
    st.divider()
    st.caption("**Modelo:** KNN colaborativo (user-based e item-based) com similaridade de "
               "cosseno, notas centralizadas e shrinkage.")
    st.caption("**Dados:** MovieLens (GroupLens).")
    if not chave_tmdb():
        st.caption("💡 Defina `TMDB_API_KEY` para mostrar os pôsteres reais dos filmes.")

# =====================================================================
# CABEÇALHO
# =====================================================================
st.markdown('<div class="hero"><h1>🎬 Movie Recommendation System</h1>'
            '<p>Recomendações de filmes com filtragem colaborativa: o sistema encontra pessoas '
            'com gosto parecido com o seu e descobre o que elas amaram e você ainda não viu.</p></div>',
            unsafe_allow_html=True)
st.write("")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Avaliações", f"{len(ratings):,}".replace(",", "."))
c2.metric("Usuários", f"{ratings.userId.nunique():,}".replace(",", "."))
c3.metric("Filmes avaliados", f"{ratings.movieId.nunique():,}".replace(",", "."))
esparsidade = 1 - len(ratings) / (ratings.userId.nunique() * ratings.movieId.nunique())
c4.metric("Matriz vazia", f"{esparsidade:.1%}".replace(".", ","),
          help="Porcentagem de pares usuário-filme sem nota. É por isso que a matriz é esparsa.")

aba_usuario, aba_gosto, aba_parecidos, aba_avaliacao, aba_como = st.tabs(
    ["🎯 Para um usuário", "✨ Monte seu gosto", "🔎 Filmes parecidos", "📊 Avaliação", "🧠 Como funciona"])

# ---------------------------------------------------------------- usuário
with aba_usuario:
    usuarios = list(modelo.user_ids)
    if "usuario" not in st.session_state:
        st.session_state.usuario = int(usuarios[0])
    col_sel, col_bot = st.columns([4, 1])
    with col_bot:
        st.write("")
        st.write("")
        if st.button("🎲 Aleatório", width="stretch"):
            st.session_state.usuario = int(pd.Series(usuarios).sample(1).iloc[0])
    with col_sel:
        usuario = st.selectbox("Escolha um usuário do MovieLens", usuarios, key="usuario",
                               format_func=lambda u: f"Usuário {u}")

    perfil = modelo.perfil(usuario)
    esq, dir_ = st.columns([1, 2.6], gap="large")
    with esq:
        st.subheader(f"👤 Usuário {usuario}")
        m1, m2 = st.columns(2)
        m1.metric("Filmes avaliados", perfil["n_avaliacoes"])
        m2.metric("Nota média", f"{perfil['media']:.2f}".replace(".", ","))
        st.markdown("**Gêneros favoritos** (notas ≥ 4)")
        barras(perfil["generos"].head(6))
        st.markdown("**Mais bem avaliados**")
        st.markdown("".join(
            f'<div class="mini"><span>{html.escape(r.clean_title)}</span>'
            f'<span class="estrelas">{estrelas(r.nota)}</span></div>'
            for r in perfil["favoritos"].itertuples()), unsafe_allow_html=True)
    with dir_:
        recs = modelo.recomendar_para_usuario(usuario, n, generos, filtro_anos)
        st.subheader("🍿 Recomendados para você")
        st.caption(f"Baseado nos {perfil['n_vizinhos']} usuários com gosto mais parecido.")
        cards(recs)

# ---------------------------------------------------------------- monte seu gosto
with aba_gosto:
    st.subheader("✨ Diga do que você gosta e receba recomendações na hora")
    st.caption("Não precisa ser um usuário do dataset: escolha alguns filmes, dê notas e o "
               "modelo item-based encontra filmes parecidos com os que você curtiu.")
    conhecidos = modelo.movies.loc[modelo.movie_ids].sort_values("n_ratings", ascending=False)
    conhecidos = conhecidos[conhecidos["n_ratings"] >= 20]

    presets = {
        "🚀 Ficção científica": "Sci-Fi", "🎨 Animação": "Animation",
        "👻 Terror": "Horror", "💖 Romance": "Romance", "🕵️ Crime": "Crime",
    }
    cols = st.columns(len(presets))
    for col, (nome, g) in zip(cols, presets.items()):
        if col.button(nome, width="stretch"):
            ids = conhecidos[conhecidos["genres"].map(lambda gs, g=g: g in gs)].head(4).index
            st.session_state.escolhidos = list(ids)

    escolhidos = st.multiselect("Filmes que você já assistiu", list(conhecidos.index),
                                key="escolhidos", format_func=lambda m: rotulo(movies, m),
                                placeholder="Digite o nome de um filme...", max_selections=12)
    notas = {}
    if escolhidos:
        cols = st.columns(min(len(escolhidos), 4))
        for i, mid in enumerate(escolhidos):
            with cols[i % len(cols)]:
                notas[mid] = st.select_slider(movies.loc[mid, "clean_title"],
                                              options=[x / 2 for x in range(1, 11)], value=4.5,
                                              key=f"nota_{mid}", format_func=lambda x: f"{x:g} ★")
        st.divider()
        cards(modelo.recomendar_por_notas(notas, n, generos, filtro_anos))
    else:
        st.info("Escolha filmes acima ou clique em um dos atalhos para começar. "
                "Enquanto isso, os mais bem avaliados do catálogo:")
        cards(modelo.populares(n, generos, filtro_anos))

# ---------------------------------------------------------------- filmes parecidos
with aba_parecidos:
    opcoes = (modelo.movies.loc[modelo.filmes_com_vizinhos()]
              .sort_values("n_ratings", ascending=False).index.tolist())
    filme = st.selectbox("Escolha um filme", opcoes, format_func=lambda m: rotulo(movies, m))
    info = movies.loc[filme]
    media = f"{info.avg_rating:.1f}".replace(".", ",")
    st.markdown(f"Quem gostou de **{html.escape(info.clean_title)}** também costuma gostar destes "
                f"filmes. Média no MovieLens: **{media} ★** em {info.n_ratings} avaliações.")
    cards(modelo.filmes_parecidos(filme, n), modo="parecido")

# ---------------------------------------------------------------- avaliação
with aba_avaliacao:
    st.subheader("📊 Quão bom é o modelo?")
    st.markdown("""
Para medir de verdade, **20% das notas de cada usuário são escondidas**. O modelo treina com o resto
e gera um top-10; conta como acerto um filme escondido que o usuário avaliou com **nota ≥ 4**.
Comparamos com um **baseline de popularidade** (recomendar os filmes mais bem avaliados para todos).
""")
    arquivo = BASE_PATH / "evaluation_results.csv"
    if st.button("▶️ Rodar avaliação agora"):
        from evaluate import avaliar
        with st.spinner("Treinando com 80% dos dados e avaliando..."):
            avaliar(ratings, movies)
    if arquivo.exists():
        res = pd.read_csv(arquivo)
        if "Modelo" in res.columns:
            st.dataframe(res.round(3), hide_index=True, width="stretch")
            st.bar_chart(res.set_index("Modelo")[["Precision@10", "NDCG@10", "HitRate@10"]], stack=False)
        else:
            st.info("Resultado em formato antigo. Clique em **Rodar avaliação agora**.")
    else:
        st.info("Ainda não há resultados. Clique em **Rodar avaliação agora** "
                "(ou rode `python src/evaluate.py`).")
    with st.expander("O que significa cada métrica?"):
        st.markdown("""
- **Precision@10**: dos 10 recomendados, quantos o usuário realmente curtiu.
- **Recall@10**: dos filmes que ele curtiu (escondidos), quantos apareceram no top-10.
- **NDCG@10**: parecido com a precisão, mas dá mais peso a acertos no topo da lista.
- **HitRate@10**: porcentagem de usuários com pelo menos um acerto.
- **Cobertura**: quanto do catálogo aparece em alguma recomendação (diversidade).
""")

# ---------------------------------------------------------------- como funciona
with aba_como:
    st.subheader("🧠 Como funciona")
    st.markdown("""
1. **Matriz usuário × filme**: as notas viram uma matriz esparsa (a maioria dos pares não tem nota).
2. **Centralização**: cada nota vira "quanto acima ou abaixo da média daquele usuário", para que
   quem dá 5 para tudo e quem é exigente sejam comparáveis.
3. **Similaridade de cosseno com shrinkage**: mede o quão parecidos são dois usuários (ou dois filmes)
   e reduz a confiança quando eles têm poucas avaliações em comum.
4. **User-KNN** (*Para um usuário*): os 30 vizinhos mais parecidos "votam" nos filmes que você não viu;
   a nota prevista é a sua média mais a opinião ponderada deles.
5. **Item-KNN** (*Monte seu gosto* e *Filmes parecidos*): cada filme guarda seus 40 filmes mais
   parecidos; isso também gera a explicação *"Porque você curtiu..."*.
6. **Avaliação offline** com Precision, Recall, NDCG, HitRate e Cobertura contra um baseline.

**Stack:** Python · Pandas · NumPy · SciPy (matrizes esparsas) · Streamlit · MovieLens
""")

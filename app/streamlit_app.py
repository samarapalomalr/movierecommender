import streamlit as st
from pathlib import Path
import sys
import pickle
import pandas as pd

# ==============================
# PATH CONFIG
# ==============================
BASE_PATH = Path(__file__).resolve().parents[1]
SRC_PATH = BASE_PATH / "src"
sys.path.append(str(SRC_PATH))

from recommender import recommend_movies, load_user_map

# ==============================
# CACHE PARA PERFORMANCE
# ==============================
@st.cache_data
def get_user_map():
    return load_user_map()

user_map = get_user_map()

# ==============================
# CONFIG
# ==============================
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# ==============================
# HEADER
# ==============================
st.title("🎬 Movie Recommendation System")

st.markdown("""
A collaborative filtering movie recommender built with **Machine Learning**.

This system analyzes user rating patterns and recommends movies based on **similar users**.
""")

st.divider()

# ==============================
# SIDEBAR
# ==============================
st.sidebar.header("⚙️ Settings")

# Selectbox apenas com IDs válidos
user_id = st.sidebar.selectbox(
    "User ID",
    options=list(user_map.keys()),
    index=0
)

n_movies = st.sidebar.slider(
    "Number of recommendations",
    min_value=5,
    max_value=30,
    value=10
)

generate = st.sidebar.button("🎬 Generate Recommendations")

# ==============================
# INFO SECTION
# ==============================
col1, col2, col3 = st.columns(3)
col1.metric("Users", f"{len(user_map)}")
col2.metric("Movies", "26K")  # você pode ajustar para o número real
col3.metric("Model", "KNN Collaborative Filtering")

st.divider()

# ==============================
# RECOMMENDATION SECTION
# ==============================
st.subheader("🎥 Movie Recommendations")

if generate:
    with st.spinner("Generating recommendations..."):
        try:
            recs = recommend_movies(
                user_id=int(user_id),
                n_recommendations=n_movies
            )

            if recs is None or recs.empty:
                st.warning("No recommendations found for this user.")
            else:
                st.markdown(f"### 👤 Recommendations for User **{user_id}**")
                st.dataframe(recs, width="stretch", hide_index=True)

        except Exception as e:
            st.error(f"Error: {e}")

else:
    st.info("Select a **User ID** in the sidebar and click **Generate Recommendations**.")

# ==============================
# FOOTER
# ==============================
st.divider()
st.markdown("""
### About this project

This recommendation system uses:

- Sparse User-Item Matrix  
- KNN Collaborative Filtering  
- Cosine Similarity  
- MovieLens Dataset  

Built with **Python, Scikit-learn and Streamlit**.
""")
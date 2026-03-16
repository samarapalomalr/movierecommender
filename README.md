# 🎬 Movie Recommendation System

Este é um sistema de recomendação de filmes baseado em **Machine Learning**, usando **KNN Collaborative Filtering** e o **MovieLens Dataset**.

O sistema analisa padrões de usuários e recomenda filmes personalizados com base em usuários similares.

---

## 💡 Funcionalidades

- Recomendação personalizada por ID de usuário
- Seleção do número de filmes recomendados
- Visualização de métricas (número de usuários, filmes e modelo)
- Fundo customizado e imagens ilustrativas
- Pipeline de recomendação otimizado com cache

---

## 🚀 Como rodar

1. Criar um ambiente virtual (opcional mas recomendado):

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

Instalar dependências:
pip install -r requirements.txt

Rodar o app:
streamlit run app/streamlit_app.py


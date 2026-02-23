# ============================================================
# app.py — CineMatch Streamlit UI
# Upgraded from ui3.py with:
#   - Semantic vs TF-IDF engine toggle
#   - Radar chart per recommendation (score breakdown)
#   - MMR diversity toggle
#   - Constraint filters (rating, language, runtime)
#   - Bayesian rating display
# ============================================================

import streamlit as st
import pickle
import pandas as pd
import numpy as np
import requests
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.recommender import CineMatchRecommender
from src.utils import validate_weights

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="CineMatch",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS — Netflix dark theme (preserved + extended)
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    * { font-family: 'Inter', sans-serif; }

    .stApp { background: #141414; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }

    h1 {
        color: #ffffff !important; font-weight: 800 !important;
        font-size: 3rem !important; letter-spacing: -0.5px !important;
        margin-bottom: 0.5rem !important;
    }
    h3 { color: #e5e5e5 !important; font-weight: 600 !important; }
    h4 { color: #ffffff !important; font-weight: 700 !important; margin-top: 2rem !important; }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #000000 0%, #1a0000 100%);
        border-right: 1px solid #2d0000;
    }
    [data-testid="stSidebar"] h1 {
        color: #e50914 !important; font-size: 2.4rem !important;
        font-weight: 900 !important; text-transform: uppercase; letter-spacing: 2px;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] .stMarkdown {
        color: #b3b3b3 !important;
    }

    .stButton>button {
        background: #e50914 !important; color: white !important;
        border: none !important; padding: 14px 28px !important;
        font-size: 1.1rem !important; font-weight: 700 !important;
        border-radius: 4px !important; transition: all 0.3s ease !important;
        text-transform: uppercase; letter-spacing: 1px;
    }
    .stButton>button:hover {
        background: #f40612 !important; transform: scale(1.03) !important;
        box-shadow: 0 8px 30px rgba(229, 9, 20, 0.5) !important;
    }

    .stSlider > label { color: #ffffff !important; font-weight: 700 !important; }
    .stSelectbox label { color: #ffffff !important; font-weight: 700 !important; }
    .stSelectbox > div > div {
        background: #2d2d2d !important; color: #ffffff !important;
        border: 1px solid #404040 !important; border-radius: 4px !important;
    }

    [data-testid="stMetricValue"] {
        color: #e50914 !important; font-size: 2rem !important; font-weight: 800 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #b3b3b3 !important; font-size: 0.85rem !important;
        text-transform: uppercase; letter-spacing: 1px;
    }

    .stAlert {
        background: rgba(229, 9, 20, 0.1) !important;
        border-left: 4px solid #e50914 !important;
        color: #ffffff !important; border-radius: 4px !important;
    }

    img {
        border-radius: 6px; transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.5);
    }
    img:hover { transform: scale(1.06); box-shadow: 0 8px 30px rgba(229,9,20,0.4); }

    .match-badge {
        display: inline-block; background: rgba(229,9,20,0.15);
        color: #e50914; padding: 4px 10px; border-radius: 3px;
        font-size: 12px; font-weight: 800; letter-spacing: 1px;
        border: 1px solid #e50914; margin: 6px 0;
    }
    .semantic-badge {
        display: inline-block; background: rgba(80,200,120,0.15);
        color: #50c878; padding: 4px 10px; border-radius: 3px;
        font-size: 11px; font-weight: 700; letter-spacing: 1px;
        border: 1px solid #50c878; margin: 4px 0;
    }
    .tfidf-badge {
        display: inline-block; background: rgba(100,150,255,0.15);
        color: #6496ff; padding: 4px 10px; border-radius: 3px;
        font-size: 11px; font-weight: 700; letter-spacing: 1px;
        border: 1px solid #6496ff; margin: 4px 0;
    }

    .section-header {
        color: #ffffff; font-size: 1.6rem; font-weight: 800;
        margin: 2rem 0 1rem 0; text-transform: uppercase;
        letter-spacing: 2px; border-left: 5px solid #e50914;
        padding-left: 1rem;
    }

    .movie-overview {
        color: #b3b3b3; font-size: 0.85rem; line-height: 1.5;
        margin: 6px 0; display: -webkit-box;
        -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden;
    }
    .movie-meta {
        color: #808080; font-size: 0.8rem; margin: 4px 0;
    }

    .streamlit-expanderHeader {
        background: #2d2d2d !important; color: #ffffff !important;
        border-radius: 4px !important; font-weight: 600 !important;
        border: 1px solid #404040 !important;
    }
    .streamlit-expanderHeader:hover {
        background: #3d3d3d !important; border-color: #e50914 !important;
    }
    .streamlit-expanderContent {
        background: #1a1a1a !important; border: 1px solid #404040 !important;
        border-top: none !important; color: #b3b3b3 !important;
    }

    .stMarkdown { color: #e5e5e5 !important; }
    .stCheckbox label { color: #ffffff !important; font-weight: 600 !important; }
    .stRadio label { color: #b3b3b3 !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# TMDB POSTER FETCH
# ============================================================
@st.cache_data(show_spinner=False)
def fetch_poster(movie_id: int) -> str:
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}"
            f"?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US",
            timeout=5
        )
        data = response.json()
        if data.get('poster_path'):
            return "https://image.tmdb.org/t/p/w500/" + data['poster_path']
    except Exception:
        pass
    return "https://via.placeholder.com/500x750?text=No+Poster"


# ============================================================
# RADAR CHART (using plotly — no extra install needed in streamlit)
# ============================================================
def render_radar_chart(scores: dict, title: str):
    """Render a radar/spider chart for the 3-axis score breakdown."""
    try:
        import plotly.graph_objects as go

        categories = ['Similarity', 'Popularity', 'Recency']
        values = [
            scores.get('similarity', 0),
            scores.get('popularity', 0),
            scores.get('recency', 0)
        ]
        # Close the loop
        values_closed = values + [values[0]]
        categories_closed = categories + [categories[0]]

        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill='toself',
            fillcolor='rgba(229, 9, 20, 0.2)',
            line=dict(color='#e50914', width=2),
            name=title
        ))
        fig.update_layout(
            polar=dict(
                bgcolor='#1a1a1a',
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    tickfont=dict(color='#808080', size=9),
                    gridcolor='#333333',
                    linecolor='#333333'
                ),
                angularaxis=dict(
                    tickfont=dict(color='#ffffff', size=11),
                    gridcolor='#333333',
                    linecolor='#333333'
                )
            ),
            paper_bgcolor='#1a1a1a',
            plot_bgcolor='#1a1a1a',
            showlegend=False,
            margin=dict(l=30, r=30, t=20, b=20),
            height=200
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    except ImportError:
        # Plotly not available — show text fallback
        st.markdown(f"**Similarity:** {scores.get('similarity', 0):.0%}")
        st.markdown(f"**Popularity:** {scores.get('popularity', 0):.0%}")
        st.markdown(f"**Recency:** {scores.get('recency', 0):.0%}")


# ============================================================
# LOAD DATA
# ============================================================
@st.cache_resource(show_spinner=True)
def load_recommender(sim_mode: str = 'semantic'):
    """Load the preprocessed movie data and similarity matrix."""

    MODELS_DIR = "models"
    MOVIE_DICT_PATH   = os.path.join(MODELS_DIR, "movie_dict.pkl")
    SEMANTIC_SIM_PATH = os.path.join(MODELS_DIR, "embedding_similarity.pkl")
    TFIDF_SIM_PATH    = os.path.join(MODELS_DIR, "count_similarity.pkl")
    LEGACY_SIM_PATH   = os.path.join(MODELS_DIR, "similarity.pkl")

    # Load movie dataframe
    if not os.path.exists(MOVIE_DICT_PATH):
        st.error("movie_dict.pkl not found. Run: `python build_model.py` first.")
        st.stop()

    with open(MOVIE_DICT_PATH, 'rb') as f:
        raw = pickle.load(f)
    movies = pd.DataFrame(raw) if isinstance(raw, dict) else raw

    # Load similarity matrix
    mode_used = sim_mode
    if sim_mode == 'semantic' and os.path.exists(SEMANTIC_SIM_PATH):
        with open(SEMANTIC_SIM_PATH, 'rb') as f:
            payload = pickle.load(f)
        sim_matrix = payload['similarity_matrix'] if isinstance(payload, dict) else payload
    elif os.path.exists(TFIDF_SIM_PATH):
        with open(TFIDF_SIM_PATH, 'rb') as f:
            payload = pickle.load(f)
        sim_matrix = payload['similarity_matrix'] if isinstance(payload, dict) else payload
        mode_used = 'tfidf'
    elif os.path.exists(LEGACY_SIM_PATH):
        with open(LEGACY_SIM_PATH, 'rb') as f:
            sim_matrix = pickle.load(f)
        mode_used = 'tfidf (legacy)'
    else:
        st.error("No similarity matrix found. Run: `python build_model.py` first.")
        st.stop()

    recommender = CineMatchRecommender(movies, sim_matrix)
    return recommender, mode_used, movies


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('<h1>CINEMATCH</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p style="color:#808080;font-size:0.85rem;margin-top:-10px;">'
        'Semantic Movie Intelligence</p>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Engine toggle ---
    st.markdown("### 🧠 SIMILARITY ENGINE")
    engine_mode = st.radio(
        "Engine",
        ["Semantic (AI)", "Keyword (TF-IDF)"],
        label_visibility="collapsed"
    )
    sim_mode = 'semantic' if engine_mode == "Semantic (AI)" else 'tfidf'

    if sim_mode == 'semantic':
        st.markdown(
            '<span class="semantic-badge">▲ SEMANTIC — Understands meaning</span>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<span class="tfidf-badge">▲ KEYWORD — Word overlap matching</span>',
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Diversity toggle ---
    st.markdown("### 🎲 DIVERSITY")
    use_mmr = st.checkbox("Enable MMR Diversity", value=True)
    if use_mmr:
        mmr_lambda = st.slider(
            "Diversity Level",
            min_value=0.3, max_value=1.0, value=0.7, step=0.05,
            help="Lower = more diverse results, Higher = more relevant results"
        )
        st.caption("Lower values increase result variety")
    else:
        mmr_lambda = 1.0

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Filters ---
    st.markdown("### 🔽 FILTERS")
    use_filters = st.checkbox("Apply Filters", value=False)

    filters = {}
    if use_filters:
        min_rating = st.slider("Min Rating", 0.0, 10.0, 6.0, 0.5)
        filters['min_rating'] = min_rating

        lang_filter = st.selectbox(
            "Language",
            ["Any", "en", "fr", "es", "de", "ja", "ko", "hi", "it"]
        )
        if lang_filter != "Any":
            filters['language'] = lang_filter

        runtime_filter = st.checkbox("Limit Runtime")
        if runtime_filter:
            max_rt = st.slider("Max Runtime (min)", 60, 240, 150, 10)
            filters['max_runtime'] = max_rt
    else:
        filters = None

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Stats (populated after data loads) ---
    st.markdown("### 📊 STATS")
    stats_placeholder = st.empty()


# ============================================================
# LOAD RECOMMENDER (mode-aware)
# ============================================================
recommender, mode_used, movies = load_recommender(sim_mode)

# Update sidebar stats
with stats_placeholder:
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.metric("Movies", f"{len(movies):,}")
    with col_m2:
        st.metric("Engine", "AI" if 'semantic' in mode_used else "KW")


# ============================================================
# MAIN — HERO SECTION
# ============================================================
st.markdown('<h1>Discover Movies</h1>', unsafe_allow_html=True)
st.markdown(
    '<p style="color:#b3b3b3;font-size:1.1rem;margin-top:0;">'
    'Powered by semantic AI — finds movies by meaning, not just keywords</p>',
    unsafe_allow_html=True
)

if 'semantic' in mode_used:
    st.markdown(
        '<span class="semantic-badge">🧠 SEMANTIC ENGINE ACTIVE — all-MiniLM-L6-v2</span>',
        unsafe_allow_html=True
    )
else:
    st.markdown(
        '<span class="tfidf-badge">📝 KEYWORD ENGINE ACTIVE — TF-IDF</span>',
        unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# MOVIE SELECTION
# ============================================================
all_titles = sorted(movies['title'].dropna().unique().tolist())

selected_movie = st.selectbox(
    "🎬 Select a Movie",
    all_titles,
    help="Pick a movie you enjoy — we'll find semantically similar ones"
)

# Show selected movie info
if selected_movie:
    query_row = movies[movies['title'] == selected_movie]
    if not query_row.empty:
        r = query_row.iloc[0]
        info_cols = st.columns([1, 4])
        with info_cols[0]:
            movie_id = int(r.get('movie_id', 0))
            poster = fetch_poster(movie_id)
            st.image(poster, width=120)
        with info_cols[1]:
            genres = r.get('genres_list', [])
            if isinstance(genres, list):
                genre_str = " · ".join(genres[:4])
            else:
                genre_str = ""
            st.markdown(
                f'<p style="color:#ffffff;font-size:1.3rem;font-weight:700;margin:0;">'
                f'{selected_movie}</p>',
                unsafe_allow_html=True
            )
            st.markdown(f'<p class="movie-meta">{genre_str}</p>', unsafe_allow_html=True)
            overview = r.get('overview', '')
            if isinstance(overview, str) and overview.strip():
                st.markdown(
                    f'<p class="movie-overview">{overview[:250]}...</p>',
                    unsafe_allow_html=True
                )
            yr = r.get('release_year', '')
            rating = r.get('vote_average', '')
            bscore = r.get('bayesian_score', '')
            meta_parts = []
            if yr:
                meta_parts.append(f"📅 {int(yr)}")
            if rating:
                meta_parts.append(f"⭐ {float(rating):.1f}/10")
            if bscore:
                meta_parts.append(f"🏆 Bayesian: {float(bscore):.2f}")
            st.markdown(
                f'<p class="movie-meta">{" &nbsp;|&nbsp; ".join(meta_parts)}</p>',
                unsafe_allow_html=True
            )

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# WEIGHT CONTROLS
# ============================================================
st.markdown('<div class="section-header">CUSTOMIZE YOUR EXPERIENCE</div>', unsafe_allow_html=True)

col_a, col_b, col_c = st.columns(3)

with col_a:
    sim_w = st.slider("🎯 CONTENT SIMILARITY", 0.0, 1.0, 0.7, 0.05)
    st.caption("How closely themes/story/people match")

with col_b:
    pop_w = st.slider("📈 QUALITY & POPULARITY", 0.0, 1.0, 0.2, 0.05)
    st.caption("Bayesian-weighted quality score (not just hype)")

with col_c:
    rec_w = st.slider("🗓️ RELEASE RECENCY", 0.0, 1.0, 0.1, 0.05)
    st.caption("Preference for newer releases")

# Auto-normalize and display
total = sim_w + pop_w + rec_w
if total > 0:
    sim_w_n = sim_w / total
    pop_w_n = pop_w / total
    rec_w_n = rec_w / total
else:
    sim_w_n, pop_w_n, rec_w_n = 0.7, 0.2, 0.1

st.info(
    f"**Active Weights →** "
    f"Similarity: {sim_w_n:.0%} | "
    f"Quality: {pop_w_n:.0%} | "
    f"Recency: {rec_w_n:.0%}"
    + (f" &nbsp;|&nbsp; 🎲 MMR diversity ON (λ={mmr_lambda:.2f})" if use_mmr else "")
)

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# RECOMMEND BUTTON
# ============================================================
if st.button("🔍 DISCOVER RECOMMENDATIONS", type="primary", use_container_width=True):
    with st.spinner("Analyzing semantic meaning and finding best matches..."):
        try:
            recs, query_info = recommender.recommend(
                movie_title=selected_movie,
                similarity_weight=sim_w_n,
                popularity_weight=pop_w_n,
                recency_weight=rec_w_n,
                top_n=5,
                use_mmr=use_mmr,
                mmr_lambda=mmr_lambda if use_mmr else 1.0,
                candidate_pool=40,
                filters=filters
            )
        except ValueError as e:
            st.error(str(e))
            st.stop()

    if recs:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">TOP PICKS FOR YOU</div>', unsafe_allow_html=True)

        if use_mmr:
            st.markdown(
                '<p style="color:#808080;font-size:0.85rem;">'
                '🎲 Results diversity-optimized with MMR — '
                'similar movies won\'t cluster together</p>',
                unsafe_allow_html=True
            )

        cols = st.columns(5)

        for i, rec in enumerate(recs):
            with cols[i]:
                # Poster
                poster_url = fetch_poster(rec['movie_id'])
                st.image(poster_url, use_container_width=True)

                # Title
                st.markdown(
                    f'<p style="color:#ffffff;font-weight:700;font-size:1rem;'
                    f'margin:8px 0 4px 0;">{rec["title"]}</p>',
                    unsafe_allow_html=True
                )

                # Match badge
                final_score = rec['scores']['final']
                st.markdown(
                    f'<div class="match-badge">{final_score:.0%} MATCH</div>',
                    unsafe_allow_html=True
                )

                # Meta
                year = rec.get('year', '')
                rating = rec.get('rating', '')
                if year or rating:
                    meta = f"{year}" + (f" · ⭐{rating}" if rating else "")
                    st.markdown(f'<p class="movie-meta">{meta}</p>', unsafe_allow_html=True)

                # Overview snippet
                overview = rec.get('overview', '')
                if isinstance(overview, str) and overview.strip():
                    st.markdown(
                        f'<p class="movie-overview">{overview[:120]}...</p>',
                        unsafe_allow_html=True
                    )

                # Expander: radar chart + full breakdown
                with st.expander("📊 SCORE ANALYSIS"):
                    render_radar_chart(rec['scores'], rec['title'])

                    st.markdown(
                        f"**Similarity:** `{rec['scores']['similarity']:.3f}` — "
                        f"thematic/narrative closeness"
                    )
                    st.markdown(
                        f"**Quality:** `{rec['scores']['popularity']:.3f}` — "
                        f"Bayesian-weighted rating"
                    )
                    st.markdown(
                        f"**Recency:** `{rec['scores']['recency']:.3f}` — "
                        f"release year score"
                    )
                    st.markdown(
                        f"**Final Score:** `{rec['scores']['final']:.3f}`"
                    )

                    directors = rec.get('director', [])
                    if directors:
                        st.markdown(f"🎬 **Director:** {', '.join(directors)}")

                    cast = rec.get('cast', [])
                    if cast:
                        st.markdown(f"🎭 **Cast:** {', '.join(cast[:3])}")

    else:
        st.warning("No recommendations found. Try adjusting filters or selecting a different movie.")

# ============================================================
# FOOTER
# ============================================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#808080;font-size:0.85rem;">'
    'Powered by TMDB API · Semantic AI (all-MiniLM-L6-v2) · '
    'Bayesian Rating · MMR Diversity · CineMatch 2024</p>',
    unsafe_allow_html=True
)
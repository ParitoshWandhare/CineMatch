# ============================================================
# app.py — CineMatch Streamlit UI
# Search is now SEMANTIC / INTENT-based:
#   - "sad love story"           → Titanic, The Notebook …
#   - "mind bending sci-fi"      → Inception, Interstellar …
#   - "funny heist with friends" → Ocean's Eleven, The Italian Job …
# Recommendations fire automatically when you pick a result.
# ============================================================

import streamlit as st
import pickle
import pandas as pd
import numpy as np
import requests
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.recommender      import CineMatchRecommender
from src.semantic_search  import SemanticSearcher
from src.utils            import validate_weights

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="CineMatch",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CSS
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

    /* Suggestion / pick buttons */
    .stButton>button {
        background: #2d2d2d !important; color: #e5e5e5 !important;
        border: 1px solid #404040 !important;
        padding: 8px 14px !important; font-size: 0.88rem !important;
        font-weight: 500 !important; border-radius: 4px !important;
        transition: all 0.2s ease !important; text-transform: none !important;
        letter-spacing: 0 !important; text-align: left !important;
        white-space: normal !important; word-wrap: break-word !important;
    }
    .stButton>button:hover {
        background: #3d3d3d !important; border-color: #e50914 !important;
        color: #ffffff !important; transform: none !important;
        box-shadow: 0 2px 12px rgba(229,9,20,0.25) !important;
    }

    /* Search input */
    .stTextInput > label {
        color: #ffffff !important; font-weight: 700 !important; font-size: 1rem !important;
    }
    .stTextInput > div > div > input {
        background: #2d2d2d !important; color: #ffffff !important;
        border: 1px solid #404040 !important; border-radius: 4px !important;
        font-size: 1rem !important; padding: 12px 16px !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #e50914 !important;
        box-shadow: 0 0 0 2px rgba(229,9,20,0.25) !important;
    }
    .stTextInput > div > div > input::placeholder { color: #606060 !important; }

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
    .intent-badge {
        display: inline-block; background: rgba(255,180,0,0.12);
        color: #ffb400; padding: 4px 10px; border-radius: 3px;
        font-size: 11px; font-weight: 700; letter-spacing: 1px;
        border: 1px solid #ffb400; margin: 4px 0;
    }

    .section-header {
        color: #ffffff; font-size: 1.6rem; font-weight: 800;
        margin: 2rem 0 1rem 0; text-transform: uppercase;
        letter-spacing: 2px; border-left: 5px solid #e50914;
        padding-left: 1rem;
    }
    .movie-overview {
        color: #b3b3b3; font-size: 0.85rem; line-height: 1.5; margin: 6px 0;
        display: -webkit-box; -webkit-line-clamp: 3;
        -webkit-box-orient: vertical; overflow: hidden;
    }
    .movie-meta { color: #808080; font-size: 0.8rem; margin: 4px 0; }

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
# TMDB POSTER — cached 24 h (posters never change)
# ============================================================
@st.cache_data(show_spinner=False, ttl=86400)
def fetch_poster(movie_id: int) -> str:
    try:
        r = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}"
            f"?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US",
            timeout=5
        )
        data = r.json()
        if data.get('poster_path'):
            return "https://image.tmdb.org/t/p/w500/" + data['poster_path']
    except Exception:
        pass
    return "https://via.placeholder.com/500x750?text=No+Poster"


# ============================================================
# RADAR CHART
# ============================================================
def render_radar_chart(scores: dict, title: str):
    try:
        import plotly.graph_objects as go
        cats = ['Similarity', 'Popularity', 'Recency']
        vals = [scores.get('similarity', 0), scores.get('popularity', 0), scores.get('recency', 0)]
        fig  = go.Figure(go.Scatterpolar(
            r=vals + [vals[0]], theta=cats + [cats[0]],
            fill='toself', fillcolor='rgba(229,9,20,0.2)',
            line=dict(color='#e50914', width=2)
        ))
        fig.update_layout(
            polar=dict(
                bgcolor='#1a1a1a',
                radialaxis=dict(visible=True, range=[0,1],
                    tickfont=dict(color='#808080', size=9),
                    gridcolor='#333', linecolor='#333'),
                angularaxis=dict(tickfont=dict(color='#fff', size=11),
                    gridcolor='#333', linecolor='#333')
            ),
            paper_bgcolor='#1a1a1a', plot_bgcolor='#1a1a1a',
            showlegend=False, margin=dict(l=30,r=30,t=20,b=20), height=200
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    except ImportError:
        for k in ('similarity','popularity','recency'):
            st.markdown(f"**{k.title()}:** {scores.get(k,0):.0%}")


# ============================================================
# LOAD RECOMMENDER  — cached at process level (shared across tabs)
# ============================================================
@st.cache_resource(show_spinner=True)
def load_recommender(sim_mode: str = 'semantic'):
    MODELS_DIR        = "models"
    MOVIE_DICT_PATH   = os.path.join(MODELS_DIR, "movie_dict.pkl")
    SEMANTIC_SIM_PATH = os.path.join(MODELS_DIR, "embedding_similarity.pkl")
    TFIDF_SIM_PATH    = os.path.join(MODELS_DIR, "count_similarity.pkl")
    LEGACY_SIM_PATH   = os.path.join(MODELS_DIR, "similarity.pkl")

    if not os.path.exists(MOVIE_DICT_PATH):
        st.error("movie_dict.pkl not found. Run: `python build_model.py` first.")
        st.stop()

    with open(MOVIE_DICT_PATH, 'rb') as f:
        raw = pickle.load(f)
    movies = pd.DataFrame(raw) if isinstance(raw, dict) else raw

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

    rec = CineMatchRecommender(movies, sim_matrix)
    return rec, mode_used, movies


# ============================================================
# LOAD SEMANTIC SEARCHER — separate cache (holds the ST model)
# ============================================================
@st.cache_resource(show_spinner=False)
def load_searcher(movies_df):
    path = os.path.join("models", "embedding_similarity.pkl")
    return SemanticSearcher(movies_df, path)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('<h1>CINEMATCH</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p style="color:#808080;font-size:0.85rem;margin-top:-10px;">'
        'Semantic Movie Intelligence</p>', unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### 🧠 SIMILARITY ENGINE")
    engine_mode = st.radio("Engine", ["Semantic (AI)", "Keyword (TF-IDF)"],
                           label_visibility="collapsed")
    sim_mode = 'semantic' if engine_mode == "Semantic (AI)" else 'tfidf'
    if sim_mode == 'semantic':
        st.markdown('<span class="semantic-badge">▲ SEMANTIC — Understands meaning</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="tfidf-badge">▲ KEYWORD — Word overlap matching</span>',
                    unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🎲 DIVERSITY")
    use_mmr    = st.checkbox("Enable MMR Diversity", value=True)
    mmr_lambda = 1.0
    if use_mmr:
        mmr_lambda = st.slider("Diversity Level", 0.3, 1.0, 0.7, 0.05,
            help="Lower = more diverse, Higher = more relevant")
        st.caption("Lower values increase result variety")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🔽 FILTERS")
    use_filters = st.checkbox("Apply Filters", value=False)
    filters = None
    if use_filters:
        filters = {}
        filters['min_rating'] = st.slider("Min Rating", 0.0, 10.0, 6.0, 0.5)
        lang = st.selectbox("Language", ["Any","en","fr","es","de","ja","ko","hi","it"])
        if lang != "Any":
            filters['language'] = lang
        if st.checkbox("Limit Runtime"):
            filters['max_runtime'] = st.slider("Max Runtime (min)", 60, 240, 150, 10)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### ⚙️ WEIGHTS")
    sim_w = st.slider("🎯 Similarity", 0.0, 1.0, 0.7, 0.05)
    pop_w = st.slider("📈 Quality",    0.0, 1.0, 0.2, 0.05)
    rec_w = st.slider("🗓️ Recency",    0.0, 1.0, 0.1, 0.05)
    _t = sim_w + pop_w + rec_w
    sim_w_n, pop_w_n, rec_w_n = (sim_w/_t, pop_w/_t, rec_w/_t) if _t > 0 else (0.7, 0.2, 0.1)
    st.caption(f"Sim {sim_w_n:.0%} · Quality {pop_w_n:.0%} · Recency {rec_w_n:.0%}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📊 STATS")
    stats_ph = st.empty()


# ============================================================
# LOAD MODELS
# ============================================================
recommender, mode_used, movies = load_recommender(sim_mode)
searcher = load_searcher(movies)

with stats_ph:
    c1, c2 = st.columns(2)
    c1.metric("Movies", f"{len(movies):,}")
    c2.metric("Engine", "AI" if 'semantic' in mode_used else "KW")


# ============================================================
# SESSION STATE
# ============================================================
for key, default in [
    ('selected_movie', None),
    ('show_recs',      False),
    ('last_query',     ''),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ============================================================
# HERO
# ============================================================
st.markdown('<h1>Discover Movies</h1>', unsafe_allow_html=True)
st.markdown(
    '<p style="color:#b3b3b3;font-size:1.1rem;margin-top:0;">'
    'Describe what you want to watch — a feeling, a theme, a mood, or a title.</p>',
    unsafe_allow_html=True
)
if searcher.available:
    st.markdown(
        '<span class="intent-badge">'
        '🔎 INTENT SEARCH ACTIVE — try "emotional war drama" or '
        '"funny heist with a twist"'
        '</span>',
        unsafe_allow_html=True
    )
elif 'semantic' in mode_used:
    st.markdown('<span class="semantic-badge">🧠 SEMANTIC ENGINE ACTIVE</span>',
                unsafe_allow_html=True)
else:
    st.markdown('<span class="tfidf-badge">📝 KEYWORD ENGINE ACTIVE</span>',
                unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ============================================================
# SEARCH BOX
# ============================================================
search_query = st.text_input(
    "🎬 What do you want to watch?",
    placeholder=(
        "Type a title, mood, or description… "
        "'mind bending thriller', 'space adventure with aliens', 'Avatar'"
    ),
    help="Semantic intent search — describe what you feel like watching"
)

# Reset confirmed selection whenever the query changes
if search_query != st.session_state.last_query:
    st.session_state.last_query     = search_query
    st.session_state.selected_movie = None
    st.session_state.show_recs      = False


# ============================================================
# LIVE SEARCH RESULTS
# Runs on every keystroke (fast — just a matrix dot product)
# ============================================================
if search_query.strip() and st.session_state.selected_movie is None:

    if searcher.available:
        # ----- Intent / semantic search -----
        results      = searcher.search(search_query.strip(), top_n=8)
        result_label = "🔎 Intent matches — click any to get recommendations instantly"
    else:
        # ----- Title substring fallback -----
        q   = search_query.strip().lower()
        all_t = movies['title'].dropna().tolist()
        sw  = [t for t in all_t if t.lower().startswith(q)]
        ct  = [t for t in all_t if q in t.lower() and not t.lower().startswith(q)]
        matched = (sw + ct)[:8]
        results = []
        for title in matched:
            row = movies[movies['title'] == title].iloc[0]
            results.append({
                'title'   : title,
                'movie_id': int(row['movie_id']),
                'score'   : 1.0,
                'overview': row.get('overview', ''),
                'year'    : int(row.get('release_year', 0)),
                'genres'  : row.get('genres_list', []),
            })
        result_label = "🔍 Title matches — click any to get recommendations instantly"

    if results:
        st.markdown(
            f'<p style="color:#808080;font-size:0.82rem;margin:8px 0 12px 0;">'
            f'{result_label}</p>',
            unsafe_allow_html=True
        )

        # Two-column card grid
        for i in range(0, len(results), 2):
            pair     = results[i:i+2]
            grid     = st.columns(2)
            for col, res in zip(grid, pair):
                with col:
                    inner = st.columns([1, 3])
                    with inner[0]:
                        st.image(fetch_poster(res['movie_id']), width=62)
                    with inner[1]:
                        g_str = " · ".join(res['genres'][:3]) if res['genres'] else ""
                        snip  = res['overview'][:85] + "…" if res['overview'] else ""
                        st.markdown(
                            f'<p style="color:#fff;font-weight:700;font-size:0.92rem;margin:0 0 2px 0;">'
                            f'{res["title"]}</p>'
                            f'<p style="color:#808080;font-size:0.75rem;margin:0 0 2px 0;">'
                            f'{res["year"]}{"  ·  " + g_str if g_str else ""}</p>'
                            f'<p style="color:#606060;font-size:0.75rem;margin:0;">{snip}</p>',
                            unsafe_allow_html=True
                        )
                    # One click → selection confirmed + recs fire
                    if st.button(
                        f'✦  Recommend similar to  "{res["title"]}"',
                        key=f"pick_{res['movie_id']}_{i}",
                        use_container_width=True
                    ):
                        st.session_state.selected_movie = res['title']
                        st.session_state.show_recs      = True
                        st.rerun()
    else:
        st.warning("No matches found. Try a different description or mood.")


# ============================================================
# SELECTED MOVIE CARD  +  AUTO RECOMMENDATIONS
# ============================================================
if st.session_state.selected_movie:
    sel = st.session_state.selected_movie

    # ---- Selected movie info ----
    qrow = movies[movies['title'] == sel]
    if not qrow.empty:
        r = qrow.iloc[0]
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<p style="color:#50c878;font-size:0.88rem;margin:0 0 10px 0;">'
            f'✅ Recommendations for  <strong>{sel}</strong></p>',
            unsafe_allow_html=True
        )
        ic = st.columns([1, 5])
        with ic[0]:
            st.image(fetch_poster(int(r.get('movie_id', 0))), width=110)
        with ic[1]:
            genres    = r.get('genres_list', [])
            genre_str = " · ".join(genres[:4]) if isinstance(genres, list) else ""
            st.markdown(
                f'<p style="color:#fff;font-size:1.25rem;font-weight:700;margin:0;">'
                f'{sel}</p>'
                f'<p class="movie-meta">{genre_str}</p>',
                unsafe_allow_html=True
            )
            ov = r.get('overview', '')
            if isinstance(ov, str) and ov.strip():
                st.markdown(f'<p class="movie-overview">{ov[:250]}…</p>',
                            unsafe_allow_html=True)
            mp = []
            if r.get('release_year'): mp.append(f"📅 {int(r['release_year'])}")
            if r.get('vote_average'): mp.append(f"⭐ {float(r['vote_average']):.1f}/10")
            if r.get('bayesian_score'): mp.append(f"🏆 Bayesian: {float(r['bayesian_score']):.2f}")
            if mp:
                st.markdown(f'<p class="movie-meta">{" &nbsp;|&nbsp; ".join(mp)}</p>',
                            unsafe_allow_html=True)

    # ---- Auto recommendations ----
    if st.session_state.show_recs:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.spinner("Finding the best matches…"):
            try:
                recs, _ = recommender.recommend(
                    movie_title       = sel,
                    similarity_weight = sim_w_n,
                    popularity_weight = pop_w_n,
                    recency_weight    = rec_w_n,
                    top_n             = 5,
                    use_mmr           = use_mmr,
                    mmr_lambda        = mmr_lambda,
                    candidate_pool    = 40,
                    filters           = filters
                )
            except ValueError as e:
                st.error(str(e))
                st.stop()

        if recs:
            st.markdown(
                '<div class="section-header">TOP PICKS FOR YOU</div>',
                unsafe_allow_html=True
            )
            if use_mmr:
                st.markdown(
                    '<p style="color:#808080;font-size:0.85rem;">'
                    '🎲 Diversity-optimised with MMR</p>',
                    unsafe_allow_html=True
                )
            cols = st.columns(5)
            for i, rec in enumerate(recs):
                with cols[i]:
                    st.image(fetch_poster(rec['movie_id']), use_container_width=True)
                    st.markdown(
                        f'<p style="color:#fff;font-weight:700;font-size:1rem;'
                        f'margin:8px 0 4px 0;">{rec["title"]}</p>',
                        unsafe_allow_html=True
                    )
                    st.markdown(
                        f'<div class="match-badge">{rec["scores"]["final"]:.0%} MATCH</div>',
                        unsafe_allow_html=True
                    )
                    yr  = rec.get('year', '')
                    rat = rec.get('rating', '')
                    if yr or rat:
                        st.markdown(
                            f'<p class="movie-meta">{yr}'
                            f'{"  ·  ⭐" + str(rat) if rat else ""}</p>',
                            unsafe_allow_html=True
                        )
                    ov2 = rec.get('overview', '')
                    if isinstance(ov2, str) and ov2.strip():
                        st.markdown(
                            f'<p class="movie-overview">{ov2[:120]}…</p>',
                            unsafe_allow_html=True
                        )
                    with st.expander("📊 Score Analysis"):
                        render_radar_chart(rec['scores'], rec['title'])
                        s = rec['scores']
                        st.markdown(f"**Similarity:** `{s['similarity']:.3f}`")
                        st.markdown(f"**Quality:**    `{s['popularity']:.3f}`")
                        st.markdown(f"**Recency:**    `{s['recency']:.3f}`")
                        st.markdown(f"**Final:**      `{s['final']:.3f}`")
                        if rec.get('director'):
                            st.markdown(f"🎬 **Director:** {', '.join(rec['director'])}")
                        if rec.get('cast'):
                            st.markdown(f"🎭 **Cast:** {', '.join(rec['cast'][:3])}")
        else:
            st.warning("No recommendations found. Try adjusting filters.")


# ============================================================
# FOOTER
# ============================================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#808080;font-size:0.85rem;">'
    'Powered by TMDB API · Intent Search (all-MiniLM-L6-v2) · '
    'Bayesian Rating · MMR Diversity · CineMatch 2024</p>',
    unsafe_allow_html=True
)
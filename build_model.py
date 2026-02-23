# ============================================================
# build_model.py
# One-time script: preprocess data, compute embeddings,
# save all artifacts to models/
#
# Run this once before launching the Streamlit app:
#   python build_model.py
#   python build_model.py --mode tfidf   (faster, no GPU needed)
# ============================================================

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd

# Allow running from project root
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_data
from src.preprocessor import preprocess
from src.embedder import CineMatchEmbedder
from src.utils import bayesian_rating, normalize_columns, normalize_recency


# ============================================================
# PATHS
# ============================================================

DATA_DIR   = "data"
MODELS_DIR = "models"

MOVIES_CSV  = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")
CREDITS_CSV = os.path.join(DATA_DIR, "tmdb_5000_credits.csv")

MOVIE_DICT_PATH    = os.path.join(MODELS_DIR, "movie_dict.pkl")
SEMANTIC_SIM_PATH  = os.path.join(MODELS_DIR, "embedding_similarity.pkl")
TFIDF_SIM_PATH     = os.path.join(MODELS_DIR, "count_similarity.pkl")


# ============================================================
# MAIN BUILD PIPELINE
# ============================================================

def build(mode: str = 'semantic', batch_size: int = 64):
    """
    Full preprocessing + embedding pipeline.

    Steps:
        1. Load & merge CSVs (safe merge on movie_id)
        2. Preprocess: parse columns, build semantic_text + tags
        3. Compute Bayesian rating, normalize all score columns
        4. Compute similarity matrix (semantic or tfidf)
        5. Save movie_dict.pkl + similarity pkl to models/

    Args:
        mode: 'semantic' (sentence-transformers) or 'tfidf' (fast fallback)
        batch_size: batch size for sentence-transformer encoding
    """

    os.makedirs(MODELS_DIR, exist_ok=True)

    # --------------------------------------------------------
    # STEP 1: LOAD
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("STEP 1: Loading data")
    print("="*60)
    df = load_data(MOVIES_CSV, CREDITS_CSV)

    # --------------------------------------------------------
    # STEP 2: PREPROCESS
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("STEP 2: Preprocessing")
    print("="*60)
    df = preprocess(df)

    # --------------------------------------------------------
    # STEP 3: COMPUTE SCORES
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("STEP 3: Computing Bayesian rating & normalizing scores")
    print("="*60)

    # Bayesian weighted rating (replaces raw popularity)
    if 'vote_average' in df.columns and 'vote_count' in df.columns:
        df['bayesian_score'] = bayesian_rating(df)
    else:
        print("[build] vote_average/vote_count missing — using popularity as fallback")
        df['bayesian_score'] = df.get('popularity', pd.Series(np.zeros(len(df))))

    # Recency: fixed 1950-2025 scale (not data-driven MinMax)
    df = normalize_recency(df, year_col='release_year', min_year=1950, max_year=2025)

    # Normalize: bayesian_score and popularity (data-driven MinMax)
    cols_to_normalize = ['bayesian_score', 'popularity']
    df = normalize_columns(df, [c for c in cols_to_normalize if c in df.columns])

    # Rename normalized cols for recommender compatibility
    rename_map = {}
    if 'release_year_norm' in df.columns:
        rename_map['release_year_norm'] = 'release_year_norm'  # keep as-is
    if 'popularity_norm' in df.columns:
        rename_map['popularity_norm'] = 'popularity_norm'       # keep as-is

    print(f"[build] Columns after normalization: {[c for c in df.columns if '_norm' in c]}")

    # --------------------------------------------------------
    # STEP 4: COMPUTE SIMILARITY
    # --------------------------------------------------------
    print("\n" + "="*60)
    print(f"STEP 4: Computing similarity matrix (mode='{mode}')")
    print("="*60)

    # Choose text input based on mode
    if mode == 'semantic':
        texts = df['semantic_text'].fillna('').tolist()
        sim_path = SEMANTIC_SIM_PATH
    else:
        texts = df['tags'].fillna('').tolist()
        sim_path = TFIDF_SIM_PATH

    embedder = CineMatchEmbedder(mode=mode)
    similarity_matrix = embedder.fit(texts, batch_size=batch_size)

    # --------------------------------------------------------
    # STEP 5: SAVE ARTIFACTS
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("STEP 5: Saving artifacts")
    print("="*60)

    # Save processed movie dataframe
    movie_dict = df.to_dict()
    with open(MOVIE_DICT_PATH, 'wb') as f:
        pickle.dump(movie_dict, f)
    print(f"[build] Saved movie_dict.pkl → {MOVIE_DICT_PATH}")

    # Save similarity matrix via embedder
    embedder.save(sim_path)

    # Also save raw similarity matrix in legacy format (for UI compatibility)
    legacy_sim_path = os.path.join(MODELS_DIR, "similarity.pkl")
    with open(legacy_sim_path, 'wb') as f:
        pickle.dump(similarity_matrix, f)
    print(f"[build] Saved raw similarity.pkl → {legacy_sim_path}")

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("BUILD COMPLETE")
    print("="*60)
    print(f"  Movies processed : {len(df)}")
    print(f"  Similarity mode  : {mode}")
    print(f"  Matrix shape     : {similarity_matrix.shape}")
    print(f"  Matrix size      : {similarity_matrix.nbytes / 1024**2:.1f} MB")
    print(f"\n  Artifacts saved to: {MODELS_DIR}/")
    print(f"    movie_dict.pkl")
    print(f"    similarity.pkl (legacy)")
    print(f"    {os.path.basename(sim_path)}")
    print("\nRun: streamlit run app.py")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CineMatch model builder — preprocess + embed + save"
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='semantic',
        choices=['semantic', 'tfidf'],
        help="Similarity mode: 'semantic' (sentence-transformers) or 'tfidf' (fast fallback)"
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=64,
        help="Batch size for sentence-transformer encoding (default: 64)"
    )

    args = parser.parse_args()
    build(mode=args.mode, batch_size=args.batch_size)
# ============================================================
# data_loader.py
# Loads and merges TMDB CSV files safely
# ============================================================

import pandas as pd
import os


def load_data(movies_path: str, credits_path: str) -> pd.DataFrame:
    """
    Load and merge TMDB movies and credits CSVs.
    Merges on movie_id (safe) instead of title (fragile).
    Filters to only 'Released' movies.
    """

    if not os.path.exists(movies_path):
        raise FileNotFoundError(f"Movies CSV not found at: {movies_path}")
    if not os.path.exists(credits_path):
        raise FileNotFoundError(f"Credits CSV not found at: {credits_path}")

    print("[data_loader] Loading movies CSV...")
    movies = pd.read_csv(movies_path)

    print("[data_loader] Loading credits CSV...")
    credits = pd.read_csv(credits_path)

    # credits.csv has column 'movie_id', movies.csv has column 'id'
    # Rename movies 'id' -> 'movie_id' for safe merge
    movies = movies.rename(columns={'id': 'movie_id'})

    print(f"[data_loader] Movies before merge: {len(movies)}")
    print(f"[data_loader] Credits before merge: {len(credits)}")

    # Merge on movie_id (safe, avoids duplicate/mismatched title issues)
    df = movies.merge(credits, on='movie_id', suffixes=('', '_credits'))

    # Drop duplicate title column from credits if present
    if 'title_credits' in df.columns:
        df.drop(columns=['title_credits'], inplace=True)

    print(f"[data_loader] After merge: {len(df)} rows")

    # Keep only Released movies (filters out rumored, in production, etc.)
    if 'status' in df.columns:
        before = len(df)
        df = df[df['status'] == 'Released']
        print(f"[data_loader] After 'Released' filter: {len(df)} rows (dropped {before - len(df)})")

    # Select only the columns we need
    columns_needed = [
        'movie_id', 'title', 'overview',
        'genres', 'keywords', 'cast', 'crew',
        'popularity', 'release_date',
        'vote_average', 'vote_count',
        'production_companies', 'runtime',
        'original_language', 'revenue', 'tagline'
    ]

    # Only keep columns that actually exist
    columns_present = [c for c in columns_needed if c in df.columns]
    missing = set(columns_needed) - set(columns_present)
    if missing:
        print(f"[data_loader] Warning: These expected columns are missing: {missing}")

    df = df[columns_present].copy()

    # Drop rows where critical fields are null
    critical = ['title', 'overview', 'genres', 'cast', 'crew']
    before = len(df)
    df.dropna(subset=[c for c in critical if c in df.columns], inplace=True)
    print(f"[data_loader] After dropping null critical fields: {len(df)} rows (dropped {before - len(df)})")

    df.reset_index(drop=True, inplace=True)

    print(f"[data_loader] Final dataset: {len(df)} movies ready.")
    return df


if __name__ == "__main__":
    # Quick test
    df = load_data(
        movies_path="data/tmdb_5000_movies.csv",
        credits_path="data/tmdb_5000_credits.csv"
    )
    print(df.head(2))
    print(df.columns.tolist())
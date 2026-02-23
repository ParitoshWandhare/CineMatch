# ============================================================
# preprocessor.py
# Cleans raw TMDB data and builds rich semantic text per movie
# ============================================================

import ast
import pandas as pd
import re


# ============================================================
# PARSER HELPERS
# ============================================================

def _parse_list_of_dicts(text: str, key: str = 'name', limit: int = None) -> list:
    """Generic parser for JSON-like stringified lists of dicts."""
    try:
        parsed = ast.literal_eval(text)
        results = [item[key] for item in parsed if key in item]
        if limit:
            results = results[:limit]
        return results
    except Exception:
        return []


def extract_genres(text: str) -> list:
    return _parse_list_of_dicts(text, 'name')


def extract_keywords(text: str) -> list:
    return _parse_list_of_dicts(text, 'name')


def extract_cast(text: str, top_n: int = 5) -> list:
    """Extract top N cast members by order."""
    return _parse_list_of_dicts(text, 'name', limit=top_n)


def extract_director(text: str) -> list:
    """Extract director(s) from crew."""
    try:
        parsed = ast.literal_eval(text)
        return [p['name'] for p in parsed if p.get('job') == 'Director']
    except Exception:
        return []


def extract_writers(text: str) -> list:
    """Extract writers/screenplay authors from crew (adds thematic signal)."""
    try:
        parsed = ast.literal_eval(text)
        return [p['name'] for p in parsed if p.get('job') in ('Writer', 'Screenplay', 'Story')]
    except Exception:
        return []


def extract_production_companies(text: str, top_n: int = 3) -> list:
    """Extract top N production company names."""
    return _parse_list_of_dicts(text, 'name', limit=top_n)


def clean_name(name: str) -> str:
    """Remove spaces from names so 'Sam Raimi' → 'SamRaimi' (avoids vectorizer splitting)."""
    return name.replace(" ", "")


def clean_text(text: str) -> str:
    """Lowercase and strip special characters from overview/tagline text."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()


# ============================================================
# MAIN PREPROCESSING FUNCTION
# ============================================================

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the raw merged DataFrame and returns a clean df with:
    - Parsed list columns (genres, keywords, cast, crew, companies)
    - A 'semantic_text' column: rich natural language sentence per movie
    - A 'tags' column: space-joined bag-of-words (for CountVectorizer fallback)
    - release_year (int)
    """

    print("[preprocessor] Parsing structured columns...")

    df = df.copy()

    # Parse JSON-like string columns
    df['genres_list']    = df['genres'].apply(extract_genres)
    df['keywords_list']  = df['keywords'].apply(extract_keywords)
    df['cast_list']      = df['cast'].apply(lambda x: extract_cast(x, top_n=5))
    df['director_list']  = df['crew'].apply(extract_director)
    df['writers_list']   = df['crew'].apply(extract_writers)

    df['companies_list'] = (
        df['production_companies'].apply(extract_production_companies)
        if 'production_companies' in df.columns
        else [[] for _ in range(len(df))]
    )

    # --------------------------------------------------------
    # SEMANTIC TEXT: Natural language sentence per movie
    # This is fed into the sentence transformer
    # --------------------------------------------------------
    print("[preprocessor] Building semantic_text column...")

    def build_semantic_text(row):
        parts = []

        # Overview (most important signal)
        if isinstance(row.get('overview'), str) and row['overview'].strip():
            parts.append(row['overview'].strip())

        # Tagline adds mood/tone
        if isinstance(row.get('tagline'), str) and row['tagline'].strip():
            parts.append(row['tagline'].strip())

        # Genres
        if row['genres_list']:
            parts.append("Genres: " + ", ".join(row['genres_list']) + ".")

        # Keywords
        if row['keywords_list']:
            parts.append("Themes: " + ", ".join(row['keywords_list'][:10]) + ".")

        # Cast
        if row['cast_list']:
            parts.append("Starring: " + ", ".join(row['cast_list']) + ".")

        # Director
        if row['director_list']:
            parts.append("Directed by: " + ", ".join(row['director_list']) + ".")

        # Writers
        if row['writers_list']:
            parts.append("Written by: " + ", ".join(row['writers_list']) + ".")

        # Production companies
        if row['companies_list']:
            parts.append("Produced by: " + ", ".join(row['companies_list']) + ".")

        return " ".join(parts)

    df['semantic_text'] = df.apply(build_semantic_text, axis=1)

    # --------------------------------------------------------
    # TAGS: Bag-of-words fallback for CountVectorizer
    # Names are collapsed (no spaces) so vectorizer treats as single token
    # --------------------------------------------------------
    print("[preprocessor] Building tags column (BoW fallback)...")

    def build_tags(row):
        tokens = []
        overview_words = clean_text(row.get('overview', '')).split()
        tokens.extend(overview_words)
        tokens.extend([clean_name(g) for g in row['genres_list']])
        tokens.extend([clean_name(k) for k in row['keywords_list']])
        tokens.extend([clean_name(c) for c in row['cast_list']])
        tokens.extend([clean_name(d) for d in row['director_list']])
        tokens.extend([clean_name(w) for w in row['writers_list']])
        tokens.extend([clean_name(co) for co in row['companies_list']])
        return " ".join(tokens)

    df['tags'] = df.apply(build_tags, axis=1)

    # --------------------------------------------------------
    # RELEASE YEAR
    # --------------------------------------------------------
    def extract_year(date_str):
        try:
            return int(str(date_str).split('-')[0])
        except Exception:
            return 0

    df['release_year'] = df['release_date'].apply(extract_year)

    # --------------------------------------------------------
    # CLEAN UP: keep only what downstream modules need
    # --------------------------------------------------------
    keep_cols = [
        'movie_id', 'title',
        'semantic_text', 'tags',
        'overview', 'tagline',
        'genres_list', 'keywords_list', 'cast_list',
        'director_list', 'companies_list',
        'popularity', 'vote_average', 'vote_count',
        'release_year', 'runtime', 'original_language',
        'revenue', 'release_date'
    ]

    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()
    df.reset_index(drop=True, inplace=True)

    print(f"[preprocessor] Done. {len(df)} movies with semantic_text ready.")
    return df


if __name__ == "__main__":
    from data_loader import load_data
    raw = load_data("data/tmdb_5000_movies.csv", "data/tmdb_5000_credits.csv")
    clean = preprocess(raw)
    print(clean[['title', 'semantic_text']].head(3).to_string())
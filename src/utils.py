# ============================================================
# utils.py
# Shared utility functions: Bayesian rating, normalization
# ============================================================

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# BAYESIAN WEIGHTED RATING (IMDB Formula)
# ============================================================

def bayesian_rating(df: pd.DataFrame,
                    vote_average_col: str = 'vote_average',
                    vote_count_col: str = 'vote_count',
                    min_votes_percentile: float = 0.70) -> pd.Series:
    """
    Computes the IMDB-style Bayesian weighted rating:

        WR = (v / (v + m)) * R + (m / (v + m)) * C

    Where:
        v = number of votes for the movie
        m = minimum votes required (percentile threshold)
        R = average rating of the movie
        C = mean rating across all movies

    This prevents a movie with 3 votes at 10.0 from outranking
    one with 10,000 votes at 8.5. Much more honest than raw popularity.

    Returns:
        pd.Series of weighted ratings, same index as df
    """
    v = df[vote_count_col].fillna(0)
    R = df[vote_average_col].fillna(0)

    # Minimum votes threshold: only movies above this percentile
    # are "qualified" — below it, the global mean heavily discounts them
    m = v.quantile(min_votes_percentile)

    # Global mean rating across all movies
    C = R.mean()

    weighted = (v / (v + m)) * R + (m / (v + m)) * C

    print(f"[utils] Bayesian rating → m (min votes @ {min_votes_percentile:.0%}): {m:.0f}, C (global mean): {C:.2f}")
    return weighted


# ============================================================
# NORMALIZATION
# ============================================================

RECENCY_MIN_YEAR = 1950
RECENCY_MAX_YEAR = 2025


def normalize_recency(df: pd.DataFrame,
                      year_col: str = 'release_year',
                      min_year: int = RECENCY_MIN_YEAR,
                      max_year: int = RECENCY_MAX_YEAR) -> pd.DataFrame:
    """
    Normalize release_year to [0.0, 1.0] using a fixed, human-interpretable scale:
        1950 → 0.0
        2025 → 1.0

    Movies outside this range are clamped (not excluded):
        - Pre-1950 films → 0.0 (treated as oldest)
        - Post-2025 films → 1.0 (treated as newest, future-proof)

    This is intentionally NOT a data-driven MinMax because that makes the
    scale shift every time you add data. A fixed scale means recency scores
    are always consistent and human-readable.
    """
    df = df.copy()

    if year_col not in df.columns:
        print(f"[utils] Warning: '{year_col}' column not found for recency normalization.")
        df['release_year_norm'] = 0.0
        return df

    years = df[year_col].fillna(min_year).astype(float)

    # Clamp to [min_year, max_year]
    years_clamped = years.clip(lower=min_year, upper=max_year)

    # Linear scale: (year - 1950) / (2025 - 1950)
    df['release_year_norm'] = (years_clamped - min_year) / (max_year - min_year)

    print(
        f"[utils] Recency normalized → scale: {min_year}=0.0 to {max_year}=1.0 | "
        f"Pre-{min_year} clamped to 0.0 | Post-{max_year} clamped to 1.0"
    )
    return df


def normalize_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Min-Max normalize specified columns (excluding release_year — use
    normalize_recency() for that), adding '_norm' suffix.
    Handles missing columns gracefully.
    """
    df = df.copy()

    # release_year should always go through normalize_recency, not here
    if 'release_year' in columns:
        columns = [c for c in columns if c != 'release_year']
        print("[utils] Skipping 'release_year' from generic normalization — use normalize_recency() instead.")

    present = [c for c in columns if c in df.columns]
    missing = set(columns) - set(present)

    if missing:
        print(f"[utils] Warning: Cannot normalize missing columns: {missing}")

    if present:
        scaler = MinMaxScaler()
        normed = scaler.fit_transform(df[present].fillna(0))
        for i, col in enumerate(present):
            df[f'{col}_norm'] = normed[:, i]

    return df


# ============================================================
# WEIGHT VALIDATION
# ============================================================

def validate_weights(*weights) -> tuple:
    """
    Ensure weights sum to 1.0. Auto-normalizes if they don't.
    Raises ValueError if all weights are zero.
    """
    total = sum(weights)
    if total == 0:
        raise ValueError("All weights are zero — cannot normalize.")
    return tuple(w / total for w in weights)


# ============================================================
# SAFE YEAR PARSER
# ============================================================

def parse_year(date_str) -> int:
    try:
        return int(str(date_str).split('-')[0])
    except Exception:
        return 0


if __name__ == "__main__":
    # Quick test
    test_df = pd.DataFrame({
        'title': ['Movie A', 'Movie B', 'Movie C'],
        'vote_average': [8.5, 6.0, 9.9],
        'vote_count': [10000, 50, 3],
        'popularity': [120.5, 30.2, 5.1]
    })

    test_df['bayesian_score'] = bayesian_rating(test_df)
    test_df = normalize_columns(test_df, ['popularity', 'bayesian_score'])
    print(test_df[['title', 'vote_average', 'vote_count', 'bayesian_score',
                   'popularity_norm', 'bayesian_score_norm']])

    w = validate_weights(0.6, 0.3, 0.1)
    print(f"\nWeights: {w} → sum={sum(w):.2f}")
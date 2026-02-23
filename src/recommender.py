# ============================================================
# recommender.py
# Core recommendation logic with:
# - User-controlled 3-axis dial (similarity / popularity / recency)
# - MMR (Maximal Marginal Relevance) diversity re-ranking
# - Full per-movie explanation output
# ============================================================

import numpy as np
import pandas as pd
from src.utils import validate_weights


# ============================================================
# MAIN RECOMMENDER CLASS
# ============================================================

class CineMatchRecommender:
    """
    Recommendation engine that wraps a precomputed similarity matrix
    and a processed movie DataFrame.

    Supports:
        - Weighted scoring: similarity + Bayesian rating + recency
        - MMR diversity re-ranking to avoid redundant results
        - Dual-mode: semantic OR tfidf similarity
        - Optional pre-filtering by genre, language, runtime
    """

    def __init__(self, movies_df: pd.DataFrame, similarity_matrix: np.ndarray):
        """
        Args:
            movies_df: Preprocessed DataFrame with normalized score columns
            similarity_matrix: (n x n) cosine similarity matrix
        """
        self.movies = movies_df.reset_index(drop=True)
        self.similarity = similarity_matrix
        self._title_to_index = {
            title: idx for idx, title in enumerate(self.movies['title'])
        }
        print(f"[recommender] Ready with {len(self.movies)} movies.")

    # --------------------------------------------------------
    # PUBLIC: MAIN RECOMMENDATION ENTRY POINT
    # --------------------------------------------------------

    def recommend(
        self,
        movie_title: str,
        similarity_weight: float = 0.7,
        popularity_weight: float = 0.2,
        recency_weight: float = 0.1,
        top_n: int = 5,
        use_mmr: bool = True,
        mmr_lambda: float = 0.7,
        candidate_pool: int = 30,
        filters: dict = None
    ) -> tuple:
        """
        Get movie recommendations with full explanations.

        Args:
            movie_title: Title of the query movie
            similarity_weight: Weight for semantic/tfidf similarity
            popularity_weight: Weight for Bayesian-rated popularity
            recency_weight: Weight for release year recency
            top_n: Number of final recommendations to return
            use_mmr: If True, apply MMR diversity re-ranking
            mmr_lambda: MMR trade-off (1.0 = pure relevance, 0.0 = pure diversity)
            candidate_pool: How many candidates to score before MMR/final cut
            filters: Optional dict for pre-filtering, e.g.:
                     {'min_rating': 6.5, 'language': 'en', 'max_runtime': 150}

        Returns:
            (recommendations: list[dict], query_movie_info: dict)
            Each recommendation dict contains: title, movie_id, scores, explanation
        """

        # --- Validate movie exists ---
        if movie_title not in self._title_to_index:
            raise ValueError(f"Movie not found: '{movie_title}'. Check title spelling.")

        query_idx = self._title_to_index[movie_title]

        # --- Validate & normalize weights ---
        sim_w, pop_w, rec_w = validate_weights(
            similarity_weight, popularity_weight, recency_weight
        )

        # --- Optional pre-filter ---
        valid_indices = self._apply_filters(filters, exclude_idx=query_idx)

        # --- Score all valid candidates ---
        candidates = self._score_candidates(
            query_idx=query_idx,
            valid_indices=valid_indices,
            sim_w=sim_w,
            pop_w=pop_w,
            rec_w=rec_w,
            pool_size=candidate_pool
        )

        # --- MMR or simple top-N ---
        if use_mmr and len(candidates) > top_n:
            selected_indices = self._mmr(
                query_idx=query_idx,
                candidate_indices=[c[0] for c in candidates],
                candidate_scores={c[0]: c[1] for c in candidates},
                top_n=top_n,
                lam=mmr_lambda
            )
        else:
            selected_indices = [c[0] for c in candidates[:top_n]]

        # --- Build output ---
        recommendations = []
        for idx in selected_indices:
            row = self.movies.iloc[idx]
            sim_score = float(self.similarity[query_idx][idx])
            pop_score = float(row.get('bayesian_score_norm', row.get('popularity_norm', 0)))
            rec_score = float(row.get('release_year_norm', row.get('recency_norm', 0)))

            # Weighted final score
            final = sim_w * sim_score + pop_w * pop_score + rec_w * rec_score

            recommendations.append({
                'title':      row['title'],
                'movie_id':   int(row['movie_id']),
                'overview':   row.get('overview', ''),
                'genres':     row.get('genres_list', []),
                'director':   row.get('director_list', []),
                'cast':       row.get('cast_list', []),
                'year':       int(row.get('release_year', 0)),
                'rating':     round(float(row.get('vote_average', 0)), 1),
                'scores': {
                    'similarity': round(sim_score, 3),
                    'popularity': round(pop_score, 3),
                    'recency':    round(rec_score, 3),
                    'final':      round(final, 3)
                }
            })

        # Query movie info for display
        query_row = self.movies.iloc[query_idx]
        query_info = {
            'title':    query_row['title'],
            'movie_id': int(query_row['movie_id']),
            'overview': query_row.get('overview', ''),
            'genres':   query_row.get('genres_list', []),
            'year':     int(query_row.get('release_year', 0)),
            'rating':   round(float(query_row.get('vote_average', 0)), 1),
        }

        return recommendations, query_info

    # --------------------------------------------------------
    # PRIVATE: SCORING
    # --------------------------------------------------------

    def _score_candidates(
        self,
        query_idx: int,
        valid_indices: list,
        sim_w: float,
        pop_w: float,
        rec_w: float,
        pool_size: int
    ) -> list:
        """Score all valid candidates and return top pool_size sorted by final score."""

        sim_scores = self.similarity[query_idx]
        scored = []

        for i in valid_indices:
            sim_score = float(sim_scores[i])
            pop_score = float(self.movies.iloc[i].get('bayesian_score_norm',
                              self.movies.iloc[i].get('popularity_norm', 0)))
            rec_score = float(self.movies.iloc[i].get('release_year_norm',
                              self.movies.iloc[i].get('recency_norm', 0)))

            final = sim_w * sim_score + pop_w * pop_score + rec_w * rec_score
            scored.append((i, final))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:pool_size]

    # --------------------------------------------------------
    # PRIVATE: MMR DIVERSITY RE-RANKING
    # --------------------------------------------------------

    def _mmr(
        self,
        query_idx: int,
        candidate_indices: list,
        candidate_scores: dict,
        top_n: int,
        lam: float
    ) -> list:
        """
        Maximal Marginal Relevance (MMR) re-ranking.

        MMR(d) = λ * Relevance(d, query) - (1 - λ) * max(Similarity(d, selected))

        This ensures that even if 5 sequels score highly, they won't all
        appear — the diversity penalty pushes different kinds of movies up.

        Args:
            lam: 1.0 = pure relevance (no diversity), 0.0 = pure diversity
        """
        selected = []
        remaining = list(candidate_indices)

        while len(selected) < top_n and remaining:
            if not selected:
                # First pick: highest relevance score
                best = max(remaining, key=lambda i: candidate_scores[i])
            else:
                # MMR score for each remaining candidate
                mmr_scores = {}
                for i in remaining:
                    relevance = candidate_scores[i]
                    # Max similarity to any already-selected movie
                    max_sim_to_selected = max(
                        float(self.similarity[i][s]) for s in selected
                    )
                    mmr_scores[i] = lam * relevance - (1 - lam) * max_sim_to_selected

                best = max(mmr_scores, key=mmr_scores.get)

            selected.append(best)
            remaining.remove(best)

        return selected

    # --------------------------------------------------------
    # PRIVATE: PRE-FILTERING
    # --------------------------------------------------------

    def _apply_filters(self, filters: dict, exclude_idx: int) -> list:
        """
        Return list of valid movie indices based on optional filters.
        Always excludes the query movie itself.

        Supported filters:
            min_rating (float): minimum vote_average
            language (str): 'en', 'fr', etc. (original_language)
            max_runtime (int): maximum runtime in minutes
            min_runtime (int): minimum runtime in minutes
        """
        mask = pd.Series([True] * len(self.movies))

        if filters:
            if 'min_rating' in filters and 'vote_average' in self.movies.columns:
                mask &= self.movies['vote_average'] >= filters['min_rating']

            if 'language' in filters and 'original_language' in self.movies.columns:
                mask &= self.movies['original_language'] == filters['language']

            if 'max_runtime' in filters and 'runtime' in self.movies.columns:
                mask &= self.movies['runtime'].fillna(999) <= filters['max_runtime']

            if 'min_runtime' in filters and 'runtime' in self.movies.columns:
                mask &= self.movies['runtime'].fillna(0) >= filters['min_runtime']

        valid = [i for i in mask[mask].index.tolist() if i != exclude_idx]
        return valid

    # --------------------------------------------------------
    # UTILITY: SEARCH MOVIES
    # --------------------------------------------------------

    def search(self, query: str, top_n: int = 10) -> list:
        """
        Fuzzy title search — returns movies whose titles contain the query string.
        Case-insensitive. Used for UI autocomplete.
        """
        q = query.lower().strip()
        matches = self.movies[self.movies['title'].str.lower().str.contains(q, na=False)]
        return matches['title'].head(top_n).tolist()


if __name__ == "__main__":
    print("recommender.py — import and use CineMatchRecommender.")
    print("Run build_model.py to generate required pickle files first.")
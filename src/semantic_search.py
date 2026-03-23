# ============================================================
# semantic_search.py
# Intent-based movie search using sentence-transformer embeddings.
#
# Instead of matching on title keywords, this encodes the user's
# free-text query ("sad love story", "mind bending sci-fi") into
# the same 384-dim space as the movie semantic_text embeddings,
# then ranks movies by cosine similarity to the query vector.
# ============================================================

import numpy as np
import pickle
import os

try:
    from sentence_transformers import SentenceTransformer
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False


SEMANTIC_MODEL_NAME = "all-MiniLM-L6-v2"


class SemanticSearcher:
    """
    Loads stored movie embeddings and ranks movies against a
    free-text query using cosine similarity.

    Usage:
        searcher = SemanticSearcher(movies_df, embeddings_path)
        results  = searcher.search("mind bending psychological thriller", top_n=8)
        # returns list of {'title': ..., 'movie_id': ..., 'score': ...}
    """

    def __init__(self, movies_df, embeddings_path: str):
        self.movies     = movies_df.reset_index(drop=True)
        self.embeddings = None   # (n_movies, 384) float32
        self.model      = None
        self._available = False

        self._load_embeddings(embeddings_path)
        self._load_model()

    # ----------------------------------------------------------
    def _load_embeddings(self, path: str):
        """Load precomputed movie embeddings from disk."""
        if not os.path.exists(path):
            print(f"[semantic_search] Embeddings not found at {path}. "
                  "Falling back to title search.")
            return

        with open(path, 'rb') as f:
            payload = pickle.load(f)

        if isinstance(payload, dict):
            emb = payload.get('embeddings')
        else:
            emb = None

        if emb is None:
            print("[semantic_search] No 'embeddings' key found in pickle. "
                  "Re-run build_model.py to regenerate with embeddings saved.")
            return

        self.embeddings = np.array(emb, dtype=np.float32)

        # Ensure L2-normalized (dot product == cosine similarity)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        self.embeddings = self.embeddings / norms

        print(f"[semantic_search] Loaded embeddings: {self.embeddings.shape}")

    def _load_model(self):
        """Load the sentence-transformer model for query encoding."""
        if not SEMANTIC_AVAILABLE:
            print("[semantic_search] sentence-transformers not installed. "
                  "pip install sentence-transformers")
            return

        if self.embeddings is None:
            return   # No point loading model if embeddings aren't there

        try:
            self.model      = SentenceTransformer(SEMANTIC_MODEL_NAME)
            self._available = True
            print(f"[semantic_search] Model ready: {SEMANTIC_MODEL_NAME}")
        except Exception as e:
            print(f"[semantic_search] Model load failed: {e}")

    # ----------------------------------------------------------
    @property
    def available(self) -> bool:
        """True if semantic search is fully operational."""
        return self._available

    # ----------------------------------------------------------
    def search(self, query: str, top_n: int = 8) -> list:
        """
        Encode query and return top_n most semantically similar movies.

        Args:
            query:  Free-text user input, e.g. "sad romantic drama set in war"
            top_n:  Number of results to return

        Returns:
            List of dicts: [{'title', 'movie_id', 'score', 'overview', 'year'}, ...]
            Sorted descending by similarity score.
        """
        if not self._available:
            return self._title_fallback(query, top_n)

        query = query.strip()
        if not query:
            return []

        # Encode query → 384-dim vector (normalized)
        query_vec = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0].astype(np.float32)   # shape: (384,)

        # Cosine similarity = dot product (both sides L2-normalized)
        scores = self.embeddings @ query_vec   # shape: (n_movies,)

        # Top-N indices descending
        top_indices = np.argsort(scores)[::-1][:top_n]

        results = []
        for idx in top_indices:
            row = self.movies.iloc[int(idx)]
            results.append({
                'title'    : row['title'],
                'movie_id' : int(row['movie_id']),
                'score'    : float(scores[idx]),
                'overview' : row.get('overview', ''),
                'year'     : int(row.get('release_year', 0)),
                'genres'   : row.get('genres_list', []),
            })

        return results

    # ----------------------------------------------------------
    def _title_fallback(self, query: str, top_n: int) -> list:
        """Simple title substring search — used when semantic unavailable."""
        q = query.lower().strip()
        mask = self.movies['title'].str.lower().str.contains(q, na=False)
        matches = self.movies[mask].head(top_n)
        return [
            {
                'title'   : row['title'],
                'movie_id': int(row['movie_id']),
                'score'   : 1.0,
                'overview': row.get('overview', ''),
                'year'    : int(row.get('release_year', 0)),
                'genres'  : row.get('genres_list', []),
            }
            for _, row in matches.iterrows()
        ]
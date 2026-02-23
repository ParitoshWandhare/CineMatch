# ============================================================
# embedder.py
# Semantic embedding using sentence-transformers
# Computes and caches cosine similarity matrix
# ============================================================

import numpy as np
import pickle
import os
from pathlib import Path

# Sentence transformer (semantic) imports
try:
    from sentence_transformers import SentenceTransformer
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    print("[embedder] WARNING: sentence-transformers not installed. "
          "Semantic mode unavailable. Run: pip install sentence-transformers")

# CountVectorizer fallback
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# MODEL NAMES
# ============================================================

# all-MiniLM-L6-v2:
#   - 384-dimensional embeddings
#   - Fast, lightweight (~80MB)
#   - Strong semantic understanding
#   - Best balance of speed vs quality for recommendation use case
SEMANTIC_MODEL_NAME = "all-MiniLM-L6-v2"


# ============================================================
# SEMANTIC EMBEDDER CLASS
# ============================================================

class CineMatchEmbedder:
    """
    Handles both semantic (sentence-transformer) and
    keyword-based (TF-IDF) similarity computation.

    Usage:
        embedder = CineMatchEmbedder(mode='semantic')
        similarity_matrix = embedder.fit(texts)
        embedder.save('models/embedding_similarity.pkl')
    """

    def __init__(self, mode: str = 'semantic'):
        """
        Args:
            mode: 'semantic' uses sentence-transformers,
                  'tfidf' uses TF-IDF cosine similarity (fast fallback)
        """
        self.mode = mode
        self.model = None
        self.embeddings = None
        self.similarity_matrix = None
        self._setup_model()

    def _setup_model(self):
        if self.mode == 'semantic':
            if not SEMANTIC_AVAILABLE:
                print("[embedder] Falling back to TF-IDF (sentence-transformers unavailable).")
                self.mode = 'tfidf'
            else:
                print(f"[embedder] Loading sentence-transformer: {SEMANTIC_MODEL_NAME}")
                self.model = SentenceTransformer(SEMANTIC_MODEL_NAME)
                print("[embedder] Model loaded.")

        if self.mode == 'tfidf':
            self.model = TfidfVectorizer(max_features=5000, stop_words='english')

    def fit(self, texts: list, batch_size: int = 64, show_progress: bool = True) -> np.ndarray:
        """
        Compute embeddings for all texts and build the full similarity matrix.

        For semantic mode: uses sentence-transformer to encode each movie's
        semantic_text into a 384-dim dense vector, then computes cosine similarity.

        For tfidf mode: uses TF-IDF sparse vectors + cosine similarity (fallback).

        Args:
            texts: list of strings (one per movie)
            batch_size: how many texts to encode at once (semantic mode only)
            show_progress: show tqdm progress bar during encoding

        Returns:
            numpy array of shape (n_movies, n_movies) — pairwise cosine similarity
        """
        print(f"[embedder] Computing similarity in '{self.mode}' mode for {len(texts)} movies...")

        if self.mode == 'semantic':
            # Encode all texts into dense vectors
            # show_progress_bar requires tqdm
            try:
                self.embeddings = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=show_progress,
                    convert_to_numpy=True,
                    normalize_embeddings=True   # L2 normalize → dot product = cosine similarity
                )
            except Exception as e:
                print(f"[embedder] Encoding error: {e}")
                raise

            # With normalized embeddings, cosine sim = dot product
            # This is faster than sklearn's cosine_similarity for large matrices
            self.similarity_matrix = np.dot(self.embeddings, self.embeddings.T)

        elif self.mode == 'tfidf':
            vectors = self.model.fit_transform(texts).toarray()
            self.similarity_matrix = cosine_similarity(vectors)

        print(f"[embedder] Similarity matrix shape: {self.similarity_matrix.shape}")
        print(f"[embedder] Matrix memory: {self.similarity_matrix.nbytes / 1024**2:.1f} MB")
        return self.similarity_matrix

    def get_similar_indices(self, movie_idx: int, top_n: int = 20) -> list:
        """
        Get top_n most similar movie indices for a given movie index.
        Excludes the movie itself (index 0 of sorted results).

        Returns:
            list of (index, score) tuples, sorted descending by score
        """
        if self.similarity_matrix is None:
            raise RuntimeError("Call fit() before get_similar_indices()")

        scores = self.similarity_matrix[movie_idx]
        # Argsort descending, skip index 0 (self)
        sorted_indices = np.argsort(scores)[::-1][1:top_n + 1]
        return [(int(i), float(scores[i])) for i in sorted_indices]

    def save(self, path: str):
        """Save the similarity matrix and embeddings to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            'mode': self.mode,
            'similarity_matrix': self.similarity_matrix,
            'embeddings': self.embeddings,
            'model_name': SEMANTIC_MODEL_NAME if self.mode == 'semantic' else 'tfidf'
        }
        with open(path, 'wb') as f:
            pickle.dump(payload, f)
        print(f"[embedder] Saved similarity data to: {path}")

    @classmethod
    def load(cls, path: str) -> 'CineMatchEmbedder':
        """Load a previously saved embedder from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Embedder file not found: {path}")

        with open(path, 'rb') as f:
            payload = pickle.load(f)

        instance = cls.__new__(cls)
        instance.mode = payload['mode']
        instance.similarity_matrix = payload['similarity_matrix']
        instance.embeddings = payload.get('embeddings')
        instance.model = None  # Model not needed after precomputation
        print(f"[embedder] Loaded similarity matrix from: {path} (mode: {instance.mode})")
        return instance


# ============================================================
# DUAL-MODE LOADER (used by recommender.py)
# ============================================================

def load_similarity(semantic_path: str, tfidf_path: str, prefer: str = 'semantic') -> tuple:
    """
    Load whichever similarity matrix is available/preferred.

    Returns:
        (similarity_matrix: np.ndarray, mode_used: str)
    """
    if prefer == 'semantic' and os.path.exists(semantic_path):
        embedder = CineMatchEmbedder.load(semantic_path)
        return embedder.similarity_matrix, 'semantic'

    elif os.path.exists(tfidf_path):
        with open(tfidf_path, 'rb') as f:
            sim = pickle.load(f)
        print(f"[embedder] Loaded TF-IDF similarity from: {tfidf_path}")
        return sim, 'tfidf'

    else:
        raise FileNotFoundError(
            "No similarity matrix found. Run build_model.py first."
        )


if __name__ == "__main__":
    # Quick smoke test with dummy texts
    sample_texts = [
        "A superhero saves the world from aliens. Action adventure. Starring Chris Evans.",
        "A man discovers he has superpowers and must fight crime in the city.",
        "Two scientists race to invent a time machine before the government stops them.",
        "A romantic comedy about two strangers who fall in love on a road trip.",
        "An animated story about a fish trying to find his family in the ocean."
    ]

    embedder = CineMatchEmbedder(mode='semantic')
    sim = embedder.fit(sample_texts, show_progress=False)
    print("\nSimilarity matrix (semantic):")
    print(np.round(sim, 3))

    similar = embedder.get_similar_indices(0, top_n=3)
    print(f"\nMost similar to movie 0: {similar}")
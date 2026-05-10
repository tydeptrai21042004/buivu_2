from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Sequence

import numpy as np


class SentenceTransformerEmbedder:
    """Open Hugging Face sentence-transformer embedder with optional cache."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", cache_dir: str | None = None, normalize: bool = True):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.normalize = normalize
        self.cache_path = Path(cache_dir) / "embedding_cache.pkl" if cache_dir else None
        self.cache: dict[str, np.ndarray] = {}
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, "rb") as f:
                self.cache = pickle.load(f)

    def _key(self, text: str) -> str:
        h = hashlib.sha256()
        h.update(self.model_name.encode("utf-8"))
        h.update(str(text).encode("utf-8", errors="ignore"))
        return h.hexdigest()

    def _save(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "wb") as f:
                pickle.dump(self.cache, f)

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        embeddings = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indices: list[int] = []
        missing_keys: list[str] = []

        for i, text in enumerate(texts):
            key = self._key(text)
            if key in self.cache:
                embeddings[i] = self.cache[key]
            else:
                missing_texts.append(text)
                missing_indices.append(i)
                missing_keys.append(key)

        if missing_texts:
            new_embs = self.model.encode(
                missing_texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
            ).astype(np.float32)
            for i, key, emb in zip(missing_indices, missing_keys, new_embs):
                self.cache[key] = emb
                embeddings[i] = emb
            self._save()

        return np.vstack(embeddings).astype(np.float32)


class HashingDummyEmbedder:
    """Small deterministic embedder for tests; no model download needed."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:  # noqa: ARG002
        vectors = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for token in str(text).lower().split():
                idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            vectors.append(vec)
        return np.vstack(vectors).astype(np.float32)

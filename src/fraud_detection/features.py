from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd

from .lexicons import FRAUD_WORD_CATEGORIES


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+", str(text).lower())


def count_category_words(text: str, word_list: Sequence[str]) -> int:
    tokens = tokenize_words(text)
    word_set = set(w.lower() for w in word_list)
    return sum(1 for token in tokens if token in word_set)


def contains_category_word(text: str, word_list: Sequence[str]) -> bool:
    tokens = set(tokenize_words(text))
    word_set = set(w.lower() for w in word_list)
    return bool(tokens.intersection(word_set))


def extract_fraud_word_frequency_features(text: str) -> dict[str, float]:
    """Word-frequency representation inspired by the paper baseline."""
    tokens = tokenize_words(text)
    n_tokens = max(len(tokens), 1)
    features: dict[str, float] = {}

    for category, words in FRAUD_WORD_CATEGORIES.items():
        count = count_category_words(text, words)
        features[f"{category}_count"] = float(count)
        features[f"{category}_per_1000_words"] = 1000.0 * count / n_tokens

    total = sum(features[f"{category}_count"] for category in FRAUD_WORD_CATEGORIES)
    features["num_tokens"] = float(n_tokens)
    features["num_chars"] = float(len(str(text)))
    features["total_fraud_words"] = float(total)
    features["total_fraud_words_per_1000_words"] = 1000.0 * total / n_tokens
    features["avg_word_length"] = float(np.mean([len(t) for t in tokens])) if tokens else 0.0
    features["type_token_ratio"] = len(set(tokens)) / n_tokens
    return features


def build_document_embedding(paragraphs: Sequence[str], embedder) -> np.ndarray:
    if not paragraphs:
        return np.zeros(embedder.dim, dtype=np.float32)
    paragraph_embeddings = embedder.encode(list(paragraphs))
    return paragraph_embeddings.mean(axis=0).astype(np.float32)


def build_category_embedding_representation(paragraphs: Sequence[str], embedder) -> np.ndarray:
    """FraudW2V-inspired category representation.

    For the Kaggle dataset, this is the single-filing adaptation:
    for each fraud category, average embeddings of chunks containing category words.
    """
    vectors = []
    for category, words in FRAUD_WORD_CATEGORIES.items():  # noqa: B007
        selected = [p for p in paragraphs if contains_category_word(p, words)]
        if not selected:
            vectors.append(np.zeros(embedder.dim, dtype=np.float32))
        else:
            vectors.append(embedder.encode(selected).mean(axis=0).astype(np.float32))
    return np.concatenate(vectors).astype(np.float32)


def build_feature_matrix(
    df: pd.DataFrame,
    embedder,
    use_document_embedding: bool = True,
    use_category_embedding: bool = True,
    use_fraud_word_features: bool = True,
):
    """Build [document embedding] + [category embeddings] + [word-frequency features]."""
    blocks = []
    artifacts: dict[str, object] = {}

    if use_document_embedding:
        doc_embeddings = [build_document_embedding(p, embedder) for p in df["paragraphs"]]
        X_doc = np.vstack(doc_embeddings).astype(np.float32)
        blocks.append(X_doc)
        artifacts["X_doc"] = X_doc

    if use_category_embedding:
        cat_embeddings = [build_category_embedding_representation(p, embedder) for p in df["paragraphs"]]
        X_cat = np.vstack(cat_embeddings).astype(np.float32)
        blocks.append(X_cat)
        artifacts["X_cat"] = X_cat

    if use_fraud_word_features:
        word_features_df = pd.DataFrame([extract_fraud_word_frequency_features(t) for t in df["text"]])
        X_words = word_features_df.values.astype(np.float32)
        blocks.append(X_words)
        artifacts["word_features_df"] = word_features_df
        artifacts["X_words"] = X_words

    if not blocks:
        raise ValueError("At least one feature block must be enabled.")

    X = np.hstack(blocks).astype(np.float32)
    y = df["label"].values.astype(int)
    artifacts["X"] = X
    artifacts["y"] = y
    return X, y, artifacts


def expected_feature_dimension(embed_dim: int, use_doc: bool = True, use_cat: bool = True, use_words: bool = True) -> int:
    dim = 0
    if use_doc:
        dim += embed_dim
    if use_cat:
        dim += len(FRAUD_WORD_CATEGORIES) * embed_dim
    if use_words:
        # 9 categories * (count + per_1000) + 6 global features = 24
        dim += len(FRAUD_WORD_CATEGORIES) * 2 + 6
    return dim

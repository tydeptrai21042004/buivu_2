from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .features import count_category_words
from .lexicons import FRAUD_WORD_CATEGORIES


@dataclass
class ParagraphMatchResult:
    added: list[str]
    deleted: list[str]
    matched_pairs: list[tuple[str, str, float]]
    similarity_matrix: np.ndarray


def cosine_similarity_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A_norm @ B_norm.T


def paragraph_matching(prev_paragraphs: Sequence[str], curr_paragraphs: Sequence[str], embedder, threshold: float = 0.85) -> ParagraphMatchResult:
    """Many-to-many paragraph matching using embedding cosine similarity.

    This mirrors the paper's matching logic but uses any embedder object with
    `.encode(texts)` and `.dim`.
    """
    prev_paragraphs = list(prev_paragraphs)
    curr_paragraphs = list(curr_paragraphs)

    if not prev_paragraphs and not curr_paragraphs:
        return ParagraphMatchResult([], [], [], np.zeros((0, 0), dtype=np.float32))
    if not prev_paragraphs:
        return ParagraphMatchResult(curr_paragraphs, [], [], np.zeros((0, len(curr_paragraphs)), dtype=np.float32))
    if not curr_paragraphs:
        return ParagraphMatchResult([], prev_paragraphs, [], np.zeros((len(prev_paragraphs), 0), dtype=np.float32))

    prev_emb = embedder.encode(prev_paragraphs)
    curr_emb = embedder.encode(curr_paragraphs)
    sim = cosine_similarity_matrix(prev_emb, curr_emb)

    matched_prev: set[int] = set()
    matched_curr: set[int] = set()
    matched_pairs: list[tuple[str, str, float]] = []

    for i in range(sim.shape[0]):
        for j in range(sim.shape[1]):
            if sim[i, j] >= threshold:
                matched_prev.add(i)
                matched_curr.add(j)
                matched_pairs.append((prev_paragraphs[i], curr_paragraphs[j], float(sim[i, j])))

    added = [p for j, p in enumerate(curr_paragraphs) if j not in matched_curr]
    deleted = [p for i, p in enumerate(prev_paragraphs) if i not in matched_prev]
    return ParagraphMatchResult(added, deleted, matched_pairs, sim)


def build_change_features_from_pair(prev_paragraphs: Sequence[str], curr_paragraphs: Sequence[str], embedder, threshold: float = 0.85) -> dict[str, float]:
    """Build ADD/DEL/UP/DOWN word-frequency features for true adjacent-year data.

    The Amit Kedia dataset usually lacks company-year sequences, but this module
    is included so the project can check the paper's full trajectory logic on
    synthetic or future EDGAR-style data.
    """
    match = paragraph_matching(prev_paragraphs, curr_paragraphs, embedder, threshold)
    added_text = " ".join(match.added)
    deleted_text = " ".join(match.deleted)

    features: dict[str, float] = {}
    for category, words in FRAUD_WORD_CATEGORIES.items():
        features[f"ADD_{category}"] = float(count_category_words(added_text, words))
        features[f"DEL_{category}"] = float(count_category_words(deleted_text, words))

        up = 0
        down = 0
        denom = max(len(match.matched_pairs), 1)
        for prev_p, curr_p, _ in match.matched_pairs:
            prev_count = count_category_words(prev_p, words)
            curr_count = count_category_words(curr_p, words)
            if curr_count > prev_count * 1.10:
                up += 1
            if curr_count < prev_count * 0.90:
                down += 1
        features[f"UP_{category}"] = up / denom
        features[f"DOWN_{category}"] = down / denom
    return features

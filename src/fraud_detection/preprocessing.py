from __future__ import annotations

import re
from typing import List


def tokenize_words_keep_order(text: str) -> list[str]:
    """Tokenize text into alphabetic words while preserving order."""
    return re.findall(r"[a-zA-Z]+", str(text).lower())


def split_into_word_chunks(text: str, chunk_words: int = 180, max_chunks: int = 80, min_chunk_words: int = 30) -> list[str]:
    """Create paragraph-like chunks from long filing text.

    The original paper processes MD&A at paragraph level. The Kaggle dataset stores
    many filings as one extremely long line, so this function creates paragraph-like
    windows by words and keeps the beginning and ending windows when the document is
    too long.
    """
    words = tokenize_words_keep_order(text)
    chunks: list[str] = []
    for start in range(0, len(words), chunk_words):
        chunk_words_list = words[start : start + chunk_words]
        if len(chunk_words_list) >= min_chunk_words:
            chunks.append(" ".join(chunk_words_list))

    if len(chunks) > max_chunks:
        half = max_chunks // 2
        chunks = chunks[:half] + chunks[-(max_chunks - half):]
    return chunks


def attach_chunks(df, text_col: str = "text", chunk_words: int = 180, max_chunks: int = 80):
    """Add paragraph-like chunks and count to dataframe."""
    df = df.copy()
    df["paragraphs"] = df[text_col].apply(lambda x: split_into_word_chunks(x, chunk_words, max_chunks))
    df["num_paragraphs"] = df["paragraphs"].apply(len)
    return df

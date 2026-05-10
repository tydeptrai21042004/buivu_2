from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def read_csv_safely(csv_path: str | Path, encodings: Iterable[str] = ("utf-8", "utf-8-sig", "latin1", "cp1252")) -> pd.DataFrame:
    """Read a CSV with common encodings."""
    last_error: Exception | None = None
    for enc in encodings:
        try:
            return pd.read_csv(csv_path, encoding=enc)
        except Exception as exc:  # pragma: no cover - depends on user file encoding
            last_error = exc
    raise RuntimeError(f"Could not read CSV file {csv_path}. Last error: {last_error}")


def map_label_to_binary(value) -> float:
    """Map labels to 1=fraud and 0=non-fraud.

    The Amit Kedia dataset uses yes/no. This function deliberately checks
    exact yes/no first so that non-fraud labels are not accidentally dropped.
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.integer, np.floating)):
        if int(value) in (0, 1):
            return int(value)
        return int(float(value) > 0)

    text = str(value).strip().lower()

    fraud_values = {"yes", "y", "true", "1", "fraud", "fraudulent", "positive"}
    non_fraud_values = {
        "no", "n", "false", "0", "non-fraud", "non fraud", "non_fraud",
        "not fraud", "not fraudulent", "legit", "legitimate", "negative",
    }

    if text in fraud_values:
        return 1
    if text in non_fraud_values:
        return 0
    if "non" in text and "fraud" in text:
        return 0
    if "fraud" in text:
        return 1
    return np.nan


def clean_filing_text(text) -> str:
    """Clean raw filing text while preserving semantic content."""
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\x00", " ")
    text = re.sub(r"&nbsp;|&#160;", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_dataframe(df_raw: pd.DataFrame, text_col: str = "Fillings", label_col: str = "Fraud", min_text_len: int = 100) -> pd.DataFrame:
    """Prepare dataframe with columns text and label."""
    if text_col not in df_raw.columns:
        raise KeyError(f"Text column '{text_col}' not found. Available: {list(df_raw.columns)}")
    if label_col not in df_raw.columns:
        raise KeyError(f"Label column '{label_col}' not found. Available: {list(df_raw.columns)}")

    df = df_raw.copy()
    df["label"] = df[label_col].apply(map_label_to_binary)
    df["text"] = df[text_col].apply(clean_filing_text)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > min_text_len].reset_index(drop=True)

    if df["label"].nunique() != 2:
        raise ValueError(
            "Prepared dataset must contain both classes. "
            f"Found labels: {df['label'].value_counts().to_dict()}"
        )
    return df

import pandas as pd

from fraud_detection.embeddings import HashingDummyEmbedder
from fraud_detection.features import build_feature_matrix, expected_feature_dimension, extract_fraud_word_frequency_features


def test_feature_dimension_matches_formula_with_dummy_embedder():
    embedder = HashingDummyEmbedder(dim=4)
    df = pd.DataFrame({
        "text": ["risk may litigation benefit " * 10, "growth profit success " * 10],
        "paragraphs": [["risk may litigation benefit"] * 2, ["growth profit success"] * 2],
        "label": [1, 0],
    })
    X, y, artifacts = build_feature_matrix(df, embedder)
    assert X.shape == (2, expected_feature_dimension(4))
    assert y.tolist() == [1, 0]
    assert artifacts["X_doc"].shape == (2, 4)


def test_fraud_word_feature_count_is_24():
    feats = extract_fraud_word_frequency_features("risk may litigation benefit growth")
    assert len(feats) == 24
    assert feats["total_fraud_words"] > 0

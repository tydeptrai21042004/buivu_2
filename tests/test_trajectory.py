import numpy as np

from fraud_detection.trajectory import build_change_features_from_pair, paragraph_matching


class FixedEmbedder:
    dim = 3

    def encode(self, texts, batch_size=64):
        vectors = []
        for t in texts:
            if "same" in t:
                vectors.append([1.0, 0.0, 0.0])
            elif "deleted" in t:
                vectors.append([0.0, 1.0, 0.0])
            elif "added" in t:
                vectors.append([0.0, -1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def test_paragraph_matching_finds_added_deleted_and_matched():
    prev = ["same paragraph risk may", "deleted paragraph loss"]
    curr = ["same paragraph risk may", "added paragraph growth"]
    result = paragraph_matching(prev, curr, FixedEmbedder(), threshold=0.95)
    assert len(result.matched_pairs) == 1
    assert result.added == ["added paragraph growth"]
    assert result.deleted == ["deleted paragraph loss"]


def test_add_del_up_down_features_exist():
    prev = ["same paragraph risk", "deleted paragraph loss"]
    curr = ["same paragraph risk risk risk", "added paragraph growth"]
    features = build_change_features_from_pair(prev, curr, FixedEmbedder(), threshold=0.95)
    assert "ADD_negative" in features
    assert "DEL_negative" in features
    assert "UP_negative" in features
    assert "DOWN_negative" in features
    assert features["ADD_positive"] >= 1
    assert features["DEL_negative"] >= 1
    assert features["UP_negative"] > 0

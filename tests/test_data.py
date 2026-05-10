import pandas as pd

from fraud_detection.data import map_label_to_binary, prepare_dataframe


def test_yes_no_labels_are_both_preserved():
    raw = pd.DataFrame({
        "Fillings": ["this is a long enough fraud filing text " * 5, "this is a long enough normal filing text " * 5],
        "Fraud": ["yes", "no"],
    })
    df = prepare_dataframe(raw)
    assert df["label"].tolist() == [1, 0]
    assert df["label"].nunique() == 2


def test_label_mapper_handles_common_values():
    assert map_label_to_binary("yes") == 1
    assert map_label_to_binary("no") == 0
    assert map_label_to_binary("fraudulent") == 1
    assert map_label_to_binary("non-fraud") == 0

from fraud_detection.lexicons import EXPECTED_PAPER_CATEGORIES, FRAUD_WORD_CATEGORIES


def test_paper_has_nine_fraud_word_categories():
    assert set(FRAUD_WORD_CATEGORIES) == EXPECTED_PAPER_CATEGORIES
    assert len(FRAUD_WORD_CATEGORIES) == 9


def test_categories_have_example_words():
    assert "risk" in FRAUD_WORD_CATEGORIES["negative"]
    assert "may" in FRAUD_WORD_CATEGORIES["uncertainty"]
    assert "litigation" in FRAUD_WORD_CATEGORIES["litigious"]
    assert "benefit" in FRAUD_WORD_CATEGORIES["reward"]

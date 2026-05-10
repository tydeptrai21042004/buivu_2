from fraud_detection.preprocessing import split_into_word_chunks


def test_long_single_line_filing_is_split_into_multiple_chunks():
    text = "risk uncertainty revenue loss growth " * 300
    chunks = split_into_word_chunks(text, chunk_words=50, max_chunks=20)
    assert len(chunks) > 1
    assert len(chunks) <= 20
    assert all(len(c.split()) >= 30 for c in chunks)


def test_max_chunks_keeps_limit():
    text = "word " * 10000
    chunks = split_into_word_chunks(text, chunk_words=50, max_chunks=10)
    assert len(chunks) == 10

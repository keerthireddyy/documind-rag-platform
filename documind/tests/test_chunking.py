from app.ingestion.chunking import chunk_text, clean_text


def test_clean_text_collapses_whitespace():
    assert clean_text("a  \t b\n\n\n\nc") == "a b\n\nc"


def test_chunk_text_empty():
    assert chunk_text("") == []


def test_chunk_text_respects_size():
    text = "Para one. " * 50 + "\n\n" + "Para two. " * 50
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)  # size + slack


def test_chunk_indices_sequential():
    chunks = chunk_text("one\n\ntwo\n\nthree", chunk_size=5, overlap=0)
    assert [c.index for c in chunks] == list(range(len(chunks)))

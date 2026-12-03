from app.chunking.chunker import chunk_records


def test_sentence_strategy_preserves_sentences_and_metadata():
    records = [{"page": 2, "section": "Methods", "text":
                "First sentence explains the model. Second sentence explains retrieval. Third sentence reports evaluation.",
                "extraction": "ocr"}]
    chunks = chunk_records(records, "doc", "a.pdf", 32, 4, strategy="sentence")
    assert chunks
    assert all(c["page"] == 2 and c["section"] == "Methods" for c in chunks)
    assert all(c["extraction"] == "ocr" for c in chunks)
    assert all(c["chunk_strategy"] == "sentence" for c in chunks)


def test_heading_strategy_does_not_merge_different_sections():
    records = [
        {"page": 1, "section": "Intro", "text": "Introduction text here."},
        {"page": 1, "section": "Methods", "text": "Methods text here."},
    ]
    chunks = chunk_records(records, "doc", "a.md", 32, 4, strategy="heading")
    assert {c["section"] for c in chunks} == {"Intro", "Methods"}

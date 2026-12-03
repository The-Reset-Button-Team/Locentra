import fitz
from app.ingestion.loaders import load_document

def test_pdf_text_extraction_preserves_page(tmp_path):
    path = tmp_path / "sample.pdf"
    doc = fitz.open(); page = doc.new_page(); page.insert_text((72, 72), "1 Introduction\nLocal semantic search project")
    doc.save(path); doc.close()
    records = load_document(path, ocr=False)
    assert records[0]["page"] == 1
    assert "Local semantic search" in records[0]["text"]
    assert records[0]["section"] == "1 Introduction"

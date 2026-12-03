from pathlib import Path
import os
import re
import fitz

SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}


def load_document(path: str | Path, ocr: bool | None = None,
                  ocr_language: str | None = None, min_text_chars: int = 30) -> list[dict]:
    """Extract local text with page/heading metadata; optionally OCR low-text PDF pages."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        use_ocr = (os.getenv("OCR_ENABLED", "false").lower() == "true") if ocr is None else ocr
        language = ocr_language or os.getenv("OCR_LANGUAGE", "eng")
        records = []
        with fitz.open(path) as pdf:
            for page_no, page in enumerate(pdf, start=1):
                page_records = _extract_pdf_page(page, page_no)
                native_chars = sum(len(r["text"]) for r in page_records)
                if use_ocr and native_chars < min_text_chars:
                    ocr_text = _ocr_page(page, language).strip()
                    if ocr_text:
                        page_records = [{"page": page_no, "text": ocr_text,
                                         "section": _first_heading(ocr_text), "extraction": "ocr"}]
                records.extend(page_records)
        return records
    if suffix in {".txt", ".md", ".markdown"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        if suffix in {".md", ".markdown"}:
            return _markdown_records(text)
        return [{"page": None, "text": text, "section": None, "extraction": "text"}] if text.strip() else []
    raise ValueError(f"Unsupported file type: {suffix}")


def _extract_pdf_page(page, page_no: int) -> list[dict]:
    """Group PDF text by visual heading cues while retaining page and section metadata."""
    try:
        data = page.get_text("dict", sort=True)
        lines, sizes = [], []
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                text = "".join(span.get("text", "") for span in spans).strip()
                if not text:
                    continue
                size = max((float(span.get("size", 0)) for span in spans), default=0.0)
                bold = any(int(span.get("flags", 0)) & 16 for span in spans)
                lines.append((text, size, bold))
                if size:
                    sizes.append(size)
        if not lines:
            return []
        median_size = sorted(sizes)[len(sizes)//2] if sizes else 0
        records, section, buffer = [], None, []

        def flush():
            body = "\n".join(buffer).strip()
            if body:
                records.append({"page": page_no, "text": body, "section": section,
                                "extraction": "text"})

        for text, size, bold in lines:
            looks_heading = (
                len(text) <= 110 and
                ((median_size and size >= median_size * 1.18) or
                 (bold and len(text.split()) <= 14) or
                 bool(re.match(r"^(\d+(?:\.\d+)*\s+|[A-Z][A-Z0-9 &:/()-]{3,}$)", text)))
            )
            if looks_heading:
                flush()
                section = text.lstrip("# ").strip()
                buffer = []
            else:
                buffer.append(text)
        flush()
        if records:
            return records
        text = page.get_text("text", sort=True).strip()
        return [{"page": page_no, "text": text, "section": _first_heading(text),
                 "extraction": "text"}] if text else []
    except Exception:
        text = page.get_text("text", sort=True).strip()
        return [{"page": page_no, "text": text, "section": _first_heading(text),
                 "extraction": "text"}] if text else []


def _ocr_page(page, language: str) -> str:
    try:
        import pytesseract
        from PIL import Image
        import io
    except ImportError as exc:
        raise RuntimeError("OCR requires: pip install -r requirements-ocr.txt and a Tesseract installation") from exc
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(image, lang=language)
    except Exception as exc:
        raise RuntimeError(f"Local Tesseract OCR failed; check executable and language '{language}': {exc}") from exc


def _first_heading(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip()
        if line and len(line) < 120 and (line.isupper() or re.match(r"^(\d+(\.\d+)*\s+|#{1,6}\s+)", line)):
            return line.lstrip("# ")
    return None


def _markdown_records(text: str) -> list[dict]:
    records, section, buffer = [], None, []
    for line in text.splitlines():
        match = re.match(r"^#{1,6}\s+(.+)", line.strip())
        if match:
            if "\n".join(buffer).strip():
                records.append({"page": None, "text": "\n".join(buffer).strip(),
                                "section": section, "extraction": "text"})
            section, buffer = match.group(1).strip(), [line]
        else:
            buffer.append(line)
    if "\n".join(buffer).strip():
        records.append({"page": None, "text": "\n".join(buffer).strip(),
                        "section": section, "extraction": "text"})
    return records

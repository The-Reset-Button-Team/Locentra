import re
import hashlib


def _words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def _count(text: str, tokenizer=None) -> int:
    if tokenizer is None:
        return len(_words(text))
    return len(tokenizer.encode(text, add_special_tokens=False))


def _decode_window(words: list[str], tokenizer=None) -> str:
    if tokenizer is None:
        return " ".join(words)
    return tokenizer.decode(words, skip_special_tokens=True).strip()


def _sentences(text: str) -> list[str]:
    text = re.sub(r"(?i)\b(e\.g|i\.e|etc|vs|fig|eq)\.", r"\1<PERIOD>", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n{2,}", text.strip())
    return [p.replace("<PERIOD>", ".").strip() for p in parts if p.strip()]


def _fixed_windows(text: str, max_tokens: int, overlap: int, tokenizer=None):
    if tokenizer is None:
        words = _words(text)
        step = max_tokens - overlap
        return [" ".join(words[i:i + max_tokens]) for i in range(0, len(words), step)]
    ids = tokenizer.encode(text, add_special_tokens=False)
    step = max_tokens - overlap
    return [_decode_window(ids[i:i + max_tokens], tokenizer)
            for i in range(0, len(ids), step)]


def _sentence_windows(sentences: list[str], max_tokens: int, overlap: int, tokenizer=None):
    chunks, current, count = [], [], 0
    for sentence in sentences:
        n = _count(sentence, tokenizer)
        if n > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current, count = [], 0
            chunks.extend(_fixed_windows(sentence, max_tokens, overlap, tokenizer))
            continue
        if current and count + n > max_tokens:
            chunks.append(" ".join(current))
            carry, carry_count = [], 0
            for previous in reversed(current):
                pn = _count(previous, tokenizer)
                if carry_count + pn > overlap:
                    break
                carry.insert(0, previous)
                carry_count += pn
            current, count = carry, carry_count
        current.append(sentence)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_records(records: list[dict], document_id: str, filename: str,
                  max_tokens: int = 384, overlap: int = 64,
                  strategy: str = "fixed", tokenizer=None) -> list[dict]:
    """Chunk page/section records while retaining provenance.

    Strategies: fixed (token windows), sentence (sentence-boundary packing),
    heading (heading/section grouping followed by sentence-boundary packing).
    When a model tokenizer is supplied, limits and token_count use its token IDs.
    Without one, whitespace words are an explicitly approximate fallback.
    """
    if max_tokens < 32 or overlap < 0 or overlap >= max_tokens:
        raise ValueError("Require max_tokens >= 32 and 0 <= overlap < max_tokens")
    if strategy not in {"fixed", "sentence", "heading"}:
        raise ValueError("strategy must be fixed, sentence, or heading")
    chunks = []
    occurrences = {}
    tokenizer_name = getattr(tokenizer, "name_or_path", "model-tokenizer") if tokenizer is not None else "whitespace-approximation"
    if strategy == "heading":
        by_key, order = {}, []
        for record in records:
            key = (record.get("page"), record.get("section"))
            if key not in by_key:
                by_key[key] = dict(record)
                by_key[key]["text"] = []
                order.append(key)
            by_key[key]["text"].append(record.get("text", ""))
        grouped = [{**by_key[k], "text": "\n".join(by_key[k]["text"])} for k in order]
    else:
        grouped = records

    for record in grouped:
        text = record.get("text", "").strip()
        if not text:
            continue
        if strategy == "fixed":
            rendered = _fixed_windows(text, max_tokens, overlap, tokenizer)
        else:
            rendered = _sentence_windows(_sentences(text), max_tokens, overlap, tokenizer)
        for rendered_text in rendered:
            if not rendered_text.strip():
                continue
            extraction = record.get("extraction", "text")
            identity = "\\0".join([
                str(document_id), str(record.get("page")), str(record.get("section")),
                strategy, tokenizer_name, str(max_tokens), str(overlap), extraction, rendered_text
            ])
            occurrence = occurrences.get(identity, 0)
            occurrences[identity] = occurrence + 1
            chunk_id = hashlib.sha256(f"{identity}\\0{occurrence}".encode("utf-8")).hexdigest()
            chunks.append({
                "chunk_id": chunk_id, "document_id": document_id,
                "filename": filename, "page": record.get("page"),
                "section": record.get("section"), "chunk_index": len(chunks),
                "text": rendered_text, "token_count": _count(rendered_text, tokenizer),
                "source_type": filename.rsplit(".", 1)[-1].lower(),
                "chunk_strategy": strategy, "extraction": extraction,
                "tokenizer": tokenizer_name
            })
    return chunks

import json
from pathlib import Path


def load_qrels(path):
    """JSONL rows: {query: str, relevant: {chunk_id: grade 0..3} or [chunk_id,...]}."""
    rows = []
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on qrels line {line_no}: {exc}") from exc
            query = row.get("query")
            relevant = row.get("relevant")
            if not isinstance(query, str) or not query.strip() or not isinstance(relevant, (dict, list)):
                raise ValueError(f"Invalid qrels row {line_no}: require non-empty query and relevant map/list")
            if query.strip() in seen:
                raise ValueError(f"Duplicate query on qrels line {line_no}")
            seen.add(query.strip())
            if isinstance(relevant, list) and any(not isinstance(cid, str) or not cid.strip() for cid in relevant):
                raise ValueError(f"Invalid relevant chunk ID on qrels line {line_no}")
            if isinstance(relevant, dict):
                for cid, grade in relevant.items():
                    if not isinstance(cid, str) or not cid.strip() or not isinstance(grade, (int, float)) or not 0 <= grade <= 3:
                        raise ValueError(f"Invalid relevance judgment on line {line_no}; grades must be 0..3")
            rows.append({"query": query.strip(), "relevant": relevant})
    if not rows:
        raise ValueError("The relevance file contains no queries")
    return rows

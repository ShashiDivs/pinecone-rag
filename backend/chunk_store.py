import json
import math
import re
import uuid
from collections import Counter, defaultdict
from pathlib import Path


STORE_DIR = Path(__file__).resolve().parent / "chunk_store"


def chunk_id(namespace: str, text: str, metadata: dict) -> str:
    source = str(metadata.get("source", ""))
    page = str(metadata.get("page", 0))
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{namespace}:{source}:{page}:{text}"))


def save_chunks(namespace: str, chunks) -> None:
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for chunk in chunks:
        metadata = dict(chunk.metadata)
        records.append(
            {
                "id": chunk_id(namespace, chunk.page_content, metadata),
                "text": chunk.page_content,
                "metadata": metadata,
            }
        )

    path = STORE_DIR / f"{namespace}.json"
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def load_chunks(namespace: str) -> list[dict]:
    path = STORE_DIR / f"{namespace}.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_search_records(namespace: str, query: str, k: int = 5) -> list[dict]:
    records = load_chunks(namespace)
    if not records:
        return []

    query_terms = tokenize(query)
    if not query_terms:
        return []

    tokenized_docs = [tokenize(record["text"]) for record in records]
    doc_freq = defaultdict(int)

    for tokens in tokenized_docs:
        for term in set(tokens):
            doc_freq[term] += 1

    scores = []
    total_docs = len(records)
    avg_doc_len = sum(len(tokens) for tokens in tokenized_docs) / max(total_docs, 1)

    for record, tokens in zip(records, tokenized_docs):
        counts = Counter(tokens)
        doc_len = len(tokens) or 1
        score = 0.0

        for term in query_terms:
            if term not in counts:
                continue
            idf = math.log((total_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5) + 1)
            numerator = counts[term] * 2.2
            denominator = counts[term] + 1.2 * (0.25 + 0.75 * doc_len / max(avg_doc_len, 1))
            score += idf * numerator / denominator

        if score:
            scores.append((score, record))

    scores.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in scores[:k]]


def keyword_search(namespace: str, query: str, k: int = 5) -> list[str]:
    return [record["text"] for record in keyword_search_records(namespace, query, k=k)]

import math
import uuid

import weaviate
from chunk_store import keyword_search_records, load_chunks
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter as QdrantFilter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.query import Filter

from config import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    INDEX_NAME,
    QDRANT_COLLECTION,
    QDRANT_URL,
    WEAVIATE_COLLECTION,
    WEAVIATE_GRPC_PORT,
    WEAVIATE_HOST,
    WEAVIATE_PORT,
    ensure_index_exists,
    validate_vector_db,
)


def get_embeddings():
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL)


def get_weaviate_client():
    return weaviate.connect_to_local(
        host=WEAVIATE_HOST,
        port=WEAVIATE_PORT,
        grpc_port=WEAVIATE_GRPC_PORT,
    )


def ensure_qdrant_collection(client):
    if client.collection_exists(collection_name=QDRANT_COLLECTION):
        return

    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(
            size=EMBEDDING_DIMENSION,
            distance=Distance.COSINE,
        ),
    )


def ensure_weaviate_collection(client):
    properties = [
        Property(name="text", data_type=DataType.TEXT),
        Property(name="namespace", data_type=DataType.TEXT),
        Property(name="source", data_type=DataType.TEXT),
        Property(name="page", data_type=DataType.INT),
        Property(name="modality", data_type=DataType.TEXT),
        Property(name="start_time", data_type=DataType.NUMBER),
        Property(name="end_time", data_type=DataType.NUMBER),
        Property(name="timestamp", data_type=DataType.NUMBER),
    ]

    if client.collections.exists(WEAVIATE_COLLECTION):
        collection = client.collections.get(WEAVIATE_COLLECTION)
        existing = {prop.name for prop in collection.config.get().properties}
        for prop in properties:
            if prop.name not in existing:
                collection.config.add_property(prop)
        return collection

    return client.collections.create(
        name=WEAVIATE_COLLECTION,
        vector_config=Configure.Vectors.self_provided(),
        properties=properties,
    )


def ingest_documents(chunks, namespace: str, vector_db: str) -> None:
    selected = validate_vector_db(vector_db)
    embeddings = get_embeddings()

    if selected == "pinecone":
        ensure_index_exists()
        vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
        vectorstore.add_documents(chunks, namespace=namespace)
        return

    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)

    if selected == "qdrant":
        ingest_qdrant_documents(chunks, vectors, namespace)
        return

    ingest_weaviate_documents(chunks, vectors, namespace)


def ingest_qdrant_documents(chunks, vectors, namespace: str) -> None:
    client = get_qdrant_client()
    ensure_qdrant_collection(client)
    points = []

    for chunk, vector in zip(chunks, vectors):
        source = str(chunk.metadata.get("source", ""))
        page = int(chunk.metadata.get("page", 0))
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{namespace}:{source}:{page}:{chunk.page_content}",
            )
        )
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    **chunk.metadata,
                    "text": chunk.page_content,
                    "namespace": namespace,
                    "source": source,
                    "page": page,
                },
            )
        )

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)


def ingest_weaviate_documents(chunks, vectors, namespace: str) -> None:
    client = get_weaviate_client()

    try:
        collection = ensure_weaviate_collection(client)
        with collection.batch.dynamic() as batch:
            for chunk, vector in zip(chunks, vectors):
                source = str(chunk.metadata.get("source", ""))
                page = int(chunk.metadata.get("page", 0))
                object_id = uuid.uuid5(
                    uuid.NAMESPACE_DNS,
                    f"{namespace}:{source}:{page}:{chunk.page_content}",
                )
                batch.add_object(
                    uuid=object_id,
                    properties={
                        **chunk.metadata,
                        "text": chunk.page_content,
                        "namespace": namespace,
                        "source": source,
                        "page": page,
                    },
                    vector=vector,
                )
    finally:
        client.close()


def cosine_similarity(left, right) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def dedupe_texts(texts: list[str]) -> list[str]:
    seen = set()
    deduped = []
    for text in texts:
        if text and text not in seen:
            seen.add(text)
            deduped.append(text)
    return deduped


def normalize_record(text: str, metadata: dict | None = None, record_id: str | None = None) -> dict:
    metadata = metadata or {}
    source = str(metadata.get("source", ""))
    page = str(metadata.get("page", 0))
    return {
        "id": record_id or str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source}:{page}:{text}")),
        "text": text,
        "metadata": metadata,
    }


def dedupe_records(records: list[dict]) -> list[dict]:
    seen = set()
    deduped = []

    for record in records:
        key = record.get("text", "") or record.get("id")
        if key and key not in seen:
            seen.add(key)
            deduped.append(record)

    return deduped


def weighted_rank_fusion(
    dense_results: list[dict],
    keyword_results: list[dict],
    k: int,
    dense_weight: float = 0.6,
) -> list[dict]:
    scores = {}
    records_by_key = {}
    keyword_weight = 1.0 - dense_weight

    for rank, record in enumerate(dense_results, start=1):
        key = record["text"]
        records_by_key[key] = record
        scores[key] = scores.get(key, 0.0) + dense_weight / rank
    for rank, record in enumerate(keyword_results, start=1):
        key = record["text"]
        records_by_key[key] = record
        scores[key] = scores.get(key, 0.0) + keyword_weight / rank

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [records_by_key[key] for key, _ in ranked[:k]]


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int, rank_constant: int = 60) -> list[dict]:
    scores = {}
    records_by_key = {}

    for results in result_lists:
        for rank, record in enumerate(results, start=1):
            key = record["text"]
            records_by_key[key] = record
            scores[key] = scores.get(key, 0.0) + 1 / (rank_constant + rank)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [records_by_key[key] for key, _ in ranked[:k]]


def mmr_select(query: str, candidates: list[dict], embeddings, k: int, lambda_mult: float = 0.5) -> list[dict]:
    candidates = dedupe_records(candidates)
    if len(candidates) <= k:
        return candidates

    candidate_texts = [record["text"] for record in candidates]
    query_vector = embeddings.embed_query(query)
    candidate_vectors = embeddings.embed_documents(candidate_texts)
    selected_indexes = []
    remaining_indexes = set(range(len(candidates)))

    while remaining_indexes and len(selected_indexes) < k:
        best_index = None
        best_score = float("-inf")

        for index in remaining_indexes:
            relevance = cosine_similarity(query_vector, candidate_vectors[index])
            diversity_penalty = 0.0

            if selected_indexes:
                diversity_penalty = max(
                    cosine_similarity(candidate_vectors[index], candidate_vectors[selected])
                    for selected in selected_indexes
                )

            score = lambda_mult * relevance - (1 - lambda_mult) * diversity_penalty
            if score > best_score:
                best_score = score
                best_index = index

        selected_indexes.append(best_index)
        remaining_indexes.remove(best_index)

    return [candidates[index] for index in selected_indexes]


def citation_label(record: dict) -> str:
    metadata = record.get("metadata", {})
    source = metadata.get("source") or metadata.get("file") or "uploaded PDF"
    modality = metadata.get("modality")
    page = metadata.get("page")
    timestamp = metadata.get("timestamp", metadata.get("start_time"))

    if timestamp is not None:
        seconds = max(0, int(float(timestamp)))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        formatted = f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
        return f"{source}, {formatted}"

    try:
        page = int(page) + 1
    except (TypeError, ValueError):
        page = None

    if page:
        return f"{source}, page {page}"
    if modality in {"image", "video_frame"}:
        return f"{source}, {modality.replace('_', ' ')}"
    return str(source)


def format_context(records: list[dict], vector_db: str) -> str:
    lines = [
        "Retrieval pipeline used: dense vector search + local BM25-style keyword search + hybrid weighted fusion + Reciprocal Rank Fusion (RRF) + Maximal Marginal Relevance (MMR).",
        f"Vector database used for dense search: {vector_db}.",
        "Use the citations below when answering.",
        "",
    ]

    for index, record in enumerate(records, start=1):
        lines.append(f"[C{index}] Source: {citation_label(record)}")
        lines.append(record["text"])
        lines.append("")

    return "\n".join(lines).strip()


def is_overview_query(query: str) -> bool:
    normalized = query.lower()
    overview_phrases = [
        "what is this file about",
        "what is this pdf about",
        "what is this document about",
        "summarize",
        "summary",
        "overview",
        "main topic",
        "main idea",
    ]
    return any(phrase in normalized for phrase in overview_phrases)


def document_overview_records(namespace: str, k: int) -> list[dict]:
    records = load_chunks(namespace)
    return records[:k]


class StrategyRetriever:
    def __init__(self, backend, namespace: str, vector_db: str, top_k: int = 5):
        self.backend = backend
        self.namespace = namespace
        self.vector_db = vector_db
        self.top_k = top_k
        self.embeddings = get_embeddings()

    def retrieve_records(self, query: str) -> list[dict]:
        k = self.top_k
        fetch_k = max(k * 4, 20)

        if is_overview_query(query):
            overview_records = document_overview_records(self.namespace, k=max(k, 6))
            if overview_records:
                return overview_records[:k]

        dense_results = self.backend.dense_search_records(query, k=fetch_k)
        keyword_results = keyword_search_records(self.namespace, query, k=fetch_k)
        hybrid_results = weighted_rank_fusion(dense_results, keyword_results, k=fetch_k)
        rrf_results = reciprocal_rank_fusion([dense_results, keyword_results, hybrid_results], k=fetch_k)
        candidates = dedupe_records(rrf_results + hybrid_results + dense_results + keyword_results)

        if not candidates:
            return document_overview_records(self.namespace, k=k)

        return mmr_select(query, candidates, self.embeddings, k=k)

    def search(self, query: str) -> str:
        return format_context(self.retrieve_records(query), self.vector_db)


class PineconeRetriever:
    def __init__(self, namespace: str):
        self.vectorstore = PineconeVectorStore(
            index_name=INDEX_NAME,
            embedding=get_embeddings(),
            namespace=namespace,
        )

    def dense_search_records(self, query: str, k: int = 5):
        docs = self.vectorstore.similarity_search(query, k=k)
        return dedupe_records(
            [
                normalize_record(
                    text=doc.page_content,
                    metadata=dict(doc.metadata),
                )
                for doc in docs
            ]
        )


class QdrantRetriever:
    def __init__(self, namespace: str):
        self.namespace = namespace
        self.embeddings = get_embeddings()

    def dense_search_records(self, query: str, k: int = 5):
        query_vector = self.embeddings.embed_query(query)
        client = get_qdrant_client()
        response = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector,
            query_filter=QdrantFilter(
                must=[
                    FieldCondition(
                        key="namespace",
                        match=MatchValue(value=self.namespace),
                    )
                ]
            ),
            limit=k,
        )
        return dedupe_records(
            [
                normalize_record(
                    text=point.payload.get("text", ""),
                    metadata={key: value for key, value in point.payload.items() if key not in {"text", "namespace"}},
                    record_id=str(point.id),
                )
                for point in response.points
            ]
        )


class WeaviateRetriever:
    def __init__(self, namespace: str):
        self.namespace = namespace
        self.embeddings = get_embeddings()

    def dense_search_records(self, query: str, k: int = 5):
        query_vector = self.embeddings.embed_query(query)
        client = get_weaviate_client()

        try:
            collection = ensure_weaviate_collection(client)
            response = collection.query.near_vector(
                near_vector=query_vector,
                limit=k,
                filters=Filter.by_property("namespace").equal(self.namespace),
            )
            return dedupe_records(
                [
                    normalize_record(
                        text=obj.properties.get("text", ""),
                        metadata={key: value for key, value in obj.properties.items() if key not in {"text", "namespace"}},
                        record_id=str(obj.uuid),
                    )
                    for obj in response.objects
                ]
            )
        finally:
            client.close()


def get_retriever(
    namespace: str,
    vector_db: str,
    top_k: int = 5,
):
    selected = validate_vector_db(vector_db)
    if selected == "pinecone":
        backend = PineconeRetriever(namespace)
    elif selected == "qdrant":
        backend = QdrantRetriever(namespace)
    else:
        backend = WeaviateRetriever(namespace)

    return StrategyRetriever(backend, namespace, selected, top_k=top_k)

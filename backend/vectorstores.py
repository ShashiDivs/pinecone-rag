import uuid

import weaviate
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
    if client.collections.exists(WEAVIATE_COLLECTION):
        return client.collections.get(WEAVIATE_COLLECTION)

    return client.collections.create(
        name=WEAVIATE_COLLECTION,
        vector_config=Configure.Vectors.self_provided(),
        properties=[
            Property(name="text", data_type=DataType.TEXT),
            Property(name="namespace", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.TEXT),
            Property(name="page", data_type=DataType.INT),
        ],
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
                        "text": chunk.page_content,
                        "namespace": namespace,
                        "source": source,
                        "page": page,
                    },
                    vector=vector,
                )
    finally:
        client.close()


class PineconeRetriever:
    def __init__(self, namespace: str):
        self.vectorstore = PineconeVectorStore(
            index_name=INDEX_NAME,
            embedding=get_embeddings(),
            namespace=namespace,
        )

    def search(self, query: str, k: int = 5):
        docs = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([doc.page_content for doc in docs])


class QdrantRetriever:
    def __init__(self, namespace: str):
        self.namespace = namespace
        self.embeddings = get_embeddings()

    def search(self, query: str, k: int = 5):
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
        return "\n\n".join(point.payload.get("text", "") for point in response.points)


class WeaviateRetriever:
    def __init__(self, namespace: str):
        self.namespace = namespace
        self.embeddings = get_embeddings()

    def search(self, query: str, k: int = 5):
        query_vector = self.embeddings.embed_query(query)
        client = get_weaviate_client()

        try:
            collection = ensure_weaviate_collection(client)
            response = collection.query.near_vector(
                near_vector=query_vector,
                limit=k,
                filters=Filter.by_property("namespace").equal(self.namespace),
            )
            return "\n\n".join(
                obj.properties.get("text", "") for obj in response.objects
            )
        finally:
            client.close()


def get_retriever(namespace: str, vector_db: str):
    selected = validate_vector_db(vector_db)
    if selected == "pinecone":
        return PineconeRetriever(namespace)
    if selected == "qdrant":
        return QdrantRetriever(namespace)
    return WeaviateRetriever(namespace)

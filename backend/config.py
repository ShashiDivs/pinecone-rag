import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv(override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

INDEX_NAME = "rag-pdf"
VECTOR_DB = os.getenv("VECTOR_DB", "pinecone").lower()
SUPPORTED_VECTOR_DBS = {"pinecone", "qdrant", "weaviate"}

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
CHAT_MODEL = "gpt-4o-mini"
TRANSCRIPTION_MODEL = os.getenv("TRANSCRIPTION_MODEL", "whisper-1")
VIDEO_FRAME_INTERVAL = int(os.getenv("VIDEO_FRAME_INTERVAL", "30"))
VIDEO_MAX_FRAMES = int(os.getenv("VIDEO_MAX_FRAMES", "20"))

WEAVIATE_HOST = os.getenv("WEAVIATE_HOST", "localhost")
WEAVIATE_PORT = int(os.getenv("WEAVIATE_PORT", "8080"))
WEAVIATE_GRPC_PORT = int(os.getenv("WEAVIATE_GRPC_PORT", "50051"))
WEAVIATE_COLLECTION = os.getenv("WEAVIATE_COLLECTION", "PdfChunk")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_chunks")


def ensure_index_exists():
    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is required when using Pinecone.")

    pc = Pinecone(api_key=PINECONE_API_KEY)
    existing = [idx.name for idx in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Created Pinecone index: {INDEX_NAME}")


def validate_vector_db(vector_db: str | None) -> str:
    selected = (vector_db or VECTOR_DB).lower()
    if selected not in SUPPORTED_VECTOR_DBS:
        supported = ", ".join(sorted(SUPPORTED_VECTOR_DBS))
        raise ValueError(f"Unsupported vector database '{selected}'. Use one of: {supported}.")
    return selected

import uuid
from pathlib import Path

from chunk_store import save_chunks
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from multimodal_ingest import describe_image, detect_modality, transcription_documents, video_documents
from vectorstores import ingest_documents


def load_documents(file_path: Path):
    modality = detect_modality(file_path)

    if modality == "pdf":
        documents = PyPDFLoader(str(file_path)).load()
        for document in documents:
            document.metadata["source"] = file_path.name
            document.metadata["modality"] = "pdf"
        return modality, documents

    if modality == "image":
        return modality, [describe_image(file_path, file_path.name)]

    if modality == "audio":
        return modality, transcription_documents(file_path, file_path.name)

    return modality, video_documents(file_path)


def ingest_file(file_path: str | Path, vector_db: str):
    path = Path(file_path)
    namespace = str(uuid.uuid4())
    modality, documents = load_documents(path)

    if not documents:
        raise ValueError(f"No retrievable content could be extracted from {path.name}.")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    save_chunks(namespace, chunks)
    ingest_documents(chunks, namespace=namespace, vector_db=vector_db)

    return {"namespace": namespace, "chunks": len(chunks), "modality": modality}


def ingest_pdf(pdf_path: str, vector_db: str):
    return ingest_file(pdf_path, vector_db)

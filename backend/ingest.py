from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid
from chunk_store import save_chunks
from vectorstores import ingest_documents

def ingest_pdf(pdf_path: str, vector_db: str):

    namespace = str(uuid.uuid4())

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)

    save_chunks(namespace, chunks)
    ingest_documents(chunks, namespace=namespace, vector_db=vector_db)

    return {"namespace": namespace, "chunks": len(chunks)}

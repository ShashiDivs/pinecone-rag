import shutil
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from ingest import ingest_file
from ingestion_registry import file_sha256, find_ingestion, save_ingestion
from multimodal_ingest import SUPPORTED_EXTENSIONS
from agent import run_agent
from ragas_evaluator import evaluate_rag
from config import (
    VECTOR_DB,
    ensure_index_exists,
    validate_vector_db,
)


UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI()

@app.on_event("startup")
async def startup_event():
    if VECTOR_DB == "pinecone":
        ensure_index_exists()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    vector_db: str = Form(default=VECTOR_DB),
):
    filename = Path(file.filename or "upload").name
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Use: {supported}")

    try:
        selected_vector_db = validate_vector_db(vector_db)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    dest = UPLOAD_DIR / filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        file_hash = file_sha256(dest)
        existing = find_ingestion(file_hash, selected_vector_db)
        if existing:
            return {
                "message": "File already ingested",
                "namespace": existing["namespace"],
                "chunks": existing["chunks"],
                "modality": existing.get("modality", "unknown"),
                "vector_db": selected_vector_db,
                "already_exists": True,
            }

        result = ingest_file(dest, selected_vector_db)
        save_ingestion(file_hash, selected_vector_db, result, filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        dest.unlink()
    
    return {
        "message": "File uploaded and ingested successfully",
        "namespace": result["namespace"],
        "chunks": result["chunks"],
        "modality": result["modality"],
        "vector_db": selected_vector_db,
        "already_exists": False,
    }


class AskRequest(BaseModel):
    question: str
    namespace: str
    vector_db: str = VECTOR_DB
    top_k: int = 5

class AskResponse(BaseModel):
    answer: str
    steps: list[dict]


class EvaluationRequest(BaseModel):
    question: str
    namespace: str
    vector_db: str = VECTOR_DB
    top_k: int = 5
    reference: str | None = None


class EvaluationResponse(BaseModel):
    answer: str
    contexts: list[str]
    scores: dict
    metrics: list[str]
    retrieval_used: str

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if not request.namespace.strip():
        raise HTTPException(status_code=400, detail="Namespace cannot be empty")
    if request.top_k < 1 or request.top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 20")

    try:
        selected_vector_db = validate_vector_db(request.vector_db)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        result = run_agent(
            request.question,
            request.namespace,
            selected_vector_db,
            request.top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return AskResponse(answer=result["answer"], steps=result["steps"])


@app.post("/evaluate", response_model=EvaluationResponse)
def evaluate(request: EvaluationRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if not request.namespace.strip():
        raise HTTPException(status_code=400, detail="Namespace cannot be empty")
    if request.top_k < 1 or request.top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 20")

    try:
        selected_vector_db = validate_vector_db(request.vector_db)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        result = evaluate_rag(
            question=request.question,
            namespace=request.namespace,
            vector_db=selected_vector_db,
            top_k=request.top_k,
            reference=request.reference,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return EvaluationResponse(**result)

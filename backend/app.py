import shutil
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from ingest import ingest_pdf
from agent import run_agent
from config import VECTOR_DB, ensure_index_exists, validate_vector_db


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
async def upload_pdf(
    file: UploadFile = File(...),
    vector_db: str = Form(default=VECTOR_DB),
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")

    try:
        selected_vector_db = validate_vector_db(vector_db)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    dest = UPLOAD_DIR / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = ingest_pdf(dest, selected_vector_db)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        dest.unlink()
    
    return {
        "message": "PDF uploaded and ingested successfully",
        "namespace": result["namespace"],
        "chunks": result["chunks"],
        "vector_db": selected_vector_db,
    }


class AskRequest(BaseModel):
    question: str
    namespace: str
    vector_db: str = VECTOR_DB

class AskResponse(BaseModel):
    answer: str
    steps: list[dict]

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if not request.namespace.strip():
        raise HTTPException(status_code=400, detail="Namespace cannot be empty")
    try:
        selected_vector_db = validate_vector_db(request.vector_db)
        result = run_agent(request.question, request.namespace, selected_vector_db)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return AskResponse(answer=result["answer"], steps=result["steps"])

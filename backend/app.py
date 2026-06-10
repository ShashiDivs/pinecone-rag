import os
import shutil
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from ingest import ingest_pdf
from agent import run_agent
from config import INDEX_NAME, ensure_index_exists


UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI()

@app.on_event("startup")
async def startup_event():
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
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    dest = UPLOAD_DIR / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = ingest_pdf(dest)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        dest.unlink()
    
    return {
        "message": "PDF uploaded and ingested successfully",
        "namespace": result["namespace"],
        "chunks": result["chunks"]
    }


class AskRequest(BaseModel):
    question: str
    namespace: str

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
        result = run_agent(request.question, request.namespace)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return AskResponse(answer=result["answer"], steps=result["steps"])
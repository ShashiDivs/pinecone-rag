# Multimodal RAG Agent

This project is a multimodal RAG application that ingests PDFs, images, audio, and video, stores derived chunks in a vector database, and answers questions through a Streamlit chat UI. The backend uses FastAPI, LangChain/LangGraph, OpenAI models, Pinecone, local Weaviate, or local Qdrant vector search, and Tavily web search as a fallback.

## Features

- Upload and ingest PDFs, images, audio, and video
- Store multimodal text representations in Pinecone, local Weaviate, or local Qdrant
- Reuse an existing ingestion when the same file is uploaded again
- Use an advanced retrieval pipeline by default: dense search, keyword search, hybrid fusion, RRF, and MMR
- Ask questions about the uploaded source
- Evaluate RAG answers with RAGAS
- Fall back to web search when the source does not contain the answer
- View basic tool reasoning in the Streamlit UI

## Requirements

- Python 3.13 or newer
- An OpenAI API key
- A Pinecone API key, if using Pinecone
- A Tavily API key
- Docker, if using local Weaviate or Qdrant
- `uv` recommended, or `pip` with `requirements.txt`

## Clone the Project

Replace the URL below with your actual GitHub repository URL:

```bash
git clone https://github.com/YOUR_USERNAME/pinecone-rag.git
cd pinecone-rag
```

If you already have the project locally, just open the project folder:

```bash
cd /path/to/pinecone-rag
```

## Environment Setup

Create a `.env` file in the project root:

```bash
touch .env
```

Add your API keys:

```env
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
TAVILY_API_KEY=your_tavily_api_key

# Optional. Defaults to pinecone.
VECTOR_DB=pinecone

# Optional Weaviate local settings.
WEAVIATE_HOST=localhost
WEAVIATE_PORT=8080
WEAVIATE_GRPC_PORT=50051
WEAVIATE_COLLECTION=PdfChunk

# Optional Qdrant local settings.
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=pdf_chunks

# Optional multimodal settings.
TRANSCRIPTION_MODEL=whisper-1
VIDEO_FRAME_INTERVAL=30
VIDEO_MAX_FRAMES=20
```

Do not commit `.env`. It is ignored by git.

## Install Dependencies

Using `uv`:

```bash
uv sync
```

Or using `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Optional: Run Local Vector Databases

If you want to use Weaviate or Qdrant instead of Pinecone, start the local Docker services from the project root:

```bash
docker compose up -d
```

Check that Weaviate is running:

```bash
curl http://localhost:8080/v1/meta
```

Check that Qdrant is running:

```bash
curl http://localhost:6333
```

The app connects to Weaviate at:

```text
http://localhost:8080
grpc://localhost:50051
```

The app connects to Qdrant at:

```text
http://localhost:6333
grpc://localhost:6334
```

Local Weaviate and local Qdrant do not need vector database API keys in this setup. You still need `OPENAI_API_KEY` because the app creates embeddings with OpenAI.

## Run the Backend

From the `backend` folder, start the FastAPI server:

```bash
cd backend
uv run uvicorn app:app --reload
```

If you are using a manually activated virtual environment instead of `uv`, run:

```bash
cd backend
uvicorn app:app --reload
```

The backend will run at:

```text
http://localhost:8000
```

You can check it with:

```bash
curl http://localhost:8000/health
```

## Run the Streamlit App

Open a second terminal from the project root and run:

```bash
uv run streamlit run frontend/streamlit-app.py
```

If you are using a manually activated virtual environment:

```bash
streamlit run frontend/streamlit-app.py
```

Streamlit will print a local URL, usually:

```text
http://localhost:8501
```

## How to Use

1. Start the backend server.
2. Start the Streamlit app.
3. Open the Streamlit URL in your browser.
4. Select a vector database from the sidebar: `pinecone`, `weaviate`, or `qdrant`.
5. Choose `Top K`.
6. Upload a PDF, image, audio file, or video from the sidebar.
7. Click **Ingest**.
8. Ask a question in the chat input.
9. Open the **RAGAS Evaluation** tab to score a test question.

The agent will search the ingested source first. If it does not contain relevant information, it can use Tavily web search.

If the same file is uploaded again for the same vector database, the backend returns the existing namespace instead of processing and upserting the file again.

## Multimodal Ingestion

Supported file types:

```text
PDF:   .pdf
Image: .png, .jpg, .jpeg, .webp
Audio: .mp3, .wav, .m4a, .ogg, .flac, .aac
Video: .mp4, .mov, .mkv, .webm, .avi
```

Each modality is converted into retrievable text while retaining source metadata:

```text
PDF   -> extracted page text
Image -> vision caption + visible text/OCR
Audio -> timestamped speech transcription
Video -> timestamped audio transcription + sampled frame captions/OCR
```

Video processing uses the bundled `imageio-ffmpeg` binary. By default it samples one frame every 30 seconds and processes at most 20 frames. Image, audio, and video ingestion call OpenAI vision/transcription APIs and therefore consume API usage.

Media citations include timestamps when available, for example:

```text
[C1] lecture.mp3, 02:05
[C2] demo.mp4, 06:12
[C3] chart.png, image
```

## RAGAS Evaluation

The Streamlit app includes a **RAGAS Evaluation** tab. It uses the currently active namespace and selected vector database.

Without a reference answer, it scores:

```text
faithfulness
answer_relevancy
```

If you provide a reference answer, it also scores:

```text
context_precision
context_recall
answer_correctness
```

RAGAS uses LLM-based evaluation, so running it will call the configured OpenAI model.

## Advanced Retrieval Pipeline

Every vector database uses the same retrieval pipeline by default:

```text
dense vector search
+ local BM25-style keyword search
+ hybrid weighted fusion
+ Reciprocal Rank Fusion (RRF)
+ Maximal Marginal Relevance (MMR)
```

Dense search runs against the selected vector database: Pinecone, Weaviate, or Qdrant. Keyword search runs against the local chunk store saved during ingestion. Hybrid fusion and RRF combine the dense and keyword rankings, then MMR reranks the candidates for diversity.

Answers from ingested sources are instructed to include citations such as `[C1]`, `[C2]`, and a short line naming the retrieval pipeline used.

## Project Structure

```text
pinecone-rag/
├── backend/
│   ├── app.py          # FastAPI routes
│   ├── agent.py        # LangGraph agent setup
│   ├── config.py       # Environment/config values
│   ├── chunk_store.py  # Local chunk text store for keyword/hybrid/RRF
│   ├── ingestion_registry.py # Tracks already-ingested files by hash
│   ├── ingest.py       # Routes and chunks all supported modalities
│   ├── multimodal_ingest.py # Image, audio, and video processing
│   ├── rag.py          # Retriever exports
│   ├── ragas_evaluator.py # RAGAS scoring endpoint logic
│   ├── vectorstores.py # Pinecone, Weaviate, and Qdrant storage/retrieval
│   ├── tools.py        # Web search tool
│   └── prompts.py      # Agent system prompt
├── frontend/
│   └── streamlit-app.py
├── docker-compose.yml  # Local Weaviate and Qdrant
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

## Common Issues

### Backend not reachable

Make sure the backend is running on port `8000`:

```bash
cd backend
uv run uvicorn app:app --reload
```

### Missing API key

Check that `.env` exists in the project root and contains:

```env
OPENAI_API_KEY=...
PINECONE_API_KEY=...
TAVILY_API_KEY=...
```

If you are using Weaviate or Qdrant only, `PINECONE_API_KEY` is not required unless `VECTOR_DB=pinecone`.

### Pinecone index issues

The app uses the index name `rag-pdf`. On backend startup, it checks whether the index exists and creates it if needed.

### Weaviate connection issues

Make sure Docker is running and the Weaviate service is up:

```bash
docker compose up -d
curl http://localhost:8080/v1/meta
```

### Qdrant connection issues

Make sure Docker is running and the Qdrant service is up:

```bash
docker compose up -d qdrant
curl http://localhost:6333
```

You can open the Qdrant dashboard at:

```text
http://localhost:6333/dashboard
```

## Notes

- Uploaded files are temporarily saved in `backend/uploads/` and removed after ingestion.
- Each new file ingestion gets a new namespace.
- Keep `uv.lock` committed so other users can install the same dependency versions.

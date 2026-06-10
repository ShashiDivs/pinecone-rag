# Pinecone RAG PDF + Web Agent

This project is a small RAG application that lets you upload a PDF, store its chunks in Pinecone, and ask questions through a Streamlit chat UI. The backend uses FastAPI, LangChain/LangGraph, OpenAI models, Pinecone vector search, and Tavily web search as a fallback.

## Features

- Upload and ingest PDF files
- Store PDF chunks in a Pinecone namespace
- Ask questions about the uploaded PDF
- Fall back to web search when the PDF does not contain the answer
- View basic tool reasoning in the Streamlit UI

## Requirements

- Python 3.13 or newer
- An OpenAI API key
- A Pinecone API key
- A Tavily API key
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
4. Upload a PDF from the sidebar.
5. Click **Ingest**.
6. Ask a question in the chat input.

The agent will search the PDF first. If the PDF does not contain relevant information, it can use Tavily web search.

## Project Structure

```text
pinecone-rag/
├── backend/
│   ├── app.py          # FastAPI routes
│   ├── agent.py        # LangGraph agent setup
│   ├── config.py       # Environment/config values
│   ├── ingest.py       # PDF loading and Pinecone ingestion
│   ├── rag.py          # Pinecone retriever
│   ├── tools.py        # Web search tool
│   └── prompts.py      # Agent system prompt
├── frontend/
│   └── streamlit-app.py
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

### Pinecone index issues

The app uses the index name `rag-pdf`. On backend startup, it checks whether the index exists and creates it if needed.

## Notes

- Uploaded PDFs are temporarily saved in `backend/uploads/` and removed after ingestion.
- Each PDF ingestion gets a new Pinecone namespace.
- Keep `uv.lock` committed so other users can install the same dependency versions.

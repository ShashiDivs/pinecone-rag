import streamlit as st
import requests

API = "http://localhost:8000"

st.set_page_config(page_title="Multimodal RAG Agent", page_icon="🔎", layout="wide")


def response_detail(resp):
    try:
        return resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text or "Request failed."


def render_steps(steps):
    for step in steps:
        tool = step.get("tool", "unknown")
        st.markdown(f"**Tool:** `{tool}`")

        if "input" in step:
            st.markdown("**Input:**")
            st.code(str(step["input"])[:600], language="text")

        if "output" in step:
            st.markdown("**Output:**")
            st.code(str(step["output"])[:600], language="text")

        st.divider()

# ── Sidebar: upload ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Source")
    vector_db = st.selectbox("Vector database", ["pinecone", "weaviate", "qdrant"])
    top_k = st.slider("Top K", min_value=1, max_value=10, value=5)
    uploaded = st.file_uploader(
        "Choose a PDF, image, audio, or video",
        type=[
            "pdf", "png", "jpg", "jpeg", "webp",
            "mp3", "wav", "m4a", "ogg", "flac", "aac",
            "mp4", "mov", "mkv", "webm", "avi",
        ],
    )

    if uploaded:
        if uploaded.type.startswith("image/"):
            st.image(uploaded, use_container_width=True)
        elif uploaded.type.startswith("audio/"):
            st.audio(uploaded)
        elif uploaded.type.startswith("video/"):
            st.video(uploaded)

        if st.button("⬆️ Ingest", use_container_width=True):
            with st.spinner(f"Embedding and uploading to {vector_db}…"):
                resp = requests.post(
                    f"{API}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    data={"vector_db": vector_db},
                )
            if resp.ok:
                data = resp.json()
                st.session_state["namespace"] = data["namespace"]
                st.session_state["vector_db"] = data["vector_db"]
                st.session_state["modality"] = data.get("modality", "unknown")
                if data.get("already_exists"):
                    st.info(
                        f"Already exists in {data['vector_db']} — using existing {data.get('modality', 'source')} ingestion with {data['chunks']} chunks."
                    )
                else:
                    st.success(
                        f"✅ Ingested {data.get('modality', 'source')} into {data['vector_db']} — {data['chunks']} chunks stored."
                    )
            else:
                st.error(response_detail(resp))

    if "namespace" in st.session_state:
        st.info(f"Active namespace: `{st.session_state['namespace']}`")
    if "vector_db" in st.session_state:
        st.info(f"Vector database: `{st.session_state['vector_db']}`")
        st.info(f"Modality: `{st.session_state.get('modality', 'unknown')}`")
        st.info("Retrieval: `hybrid + RRF + MMR`")

    st.divider()
    st.markdown(
        "**Flow**\n"
        "1. Upload a source\n"
        "2. Ask anything\n"
        "3. Agent checks the source first\n"
        "4. Falls back to web search"
    )

# ── Main: chat ───────────────────────────────────────────────────────────────
st.title("Multimodal RAG Agent")
st.caption("Ask questions about PDFs, images, audio, and video, with web fallback when needed.")

chat_tab, eval_tab = st.tabs(["Chat", "RAGAS Evaluation"])

if "messages" not in st.session_state:
    st.session_state["messages"] = []

with chat_tab:
    # Render history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("steps"):
                with st.expander("🔎 Agent reasoning"):
                    render_steps(msg["steps"])

    # Input
    if question := st.chat_input("Ask a question about your ingested source or anything else..."):
        if "namespace" not in st.session_state:
            st.warning("Please upload and ingest a source first.")
            st.stop()
        if vector_db != st.session_state.get("vector_db"):
            st.warning("Please ingest the source into the selected vector database first.")
            st.stop()

        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    resp = requests.post(
                        f"{API}/ask",
                        json={
                            "question": question,
                            "namespace": st.session_state["namespace"],
                            "vector_db": st.session_state["vector_db"],
                            "top_k": top_k,
                        },
                        timeout=60,
                    )
                    if not resp.ok:
                        answer = f"❌ Error: {response_detail(resp)}"
                        steps = []
                    else:
                        data = resp.json()
                        answer = data["answer"]
                        steps = data.get("steps", [])
                except requests.exceptions.ConnectionError:
                    answer = "❌ Backend not reachable. Run `uvicorn app:app --reload` in `/backend`."
                    steps = []
                except Exception as e:
                    answer = f"❌ Error: {e}"
                    steps = []

            st.markdown(answer)
            if steps:
                with st.expander("🔎 Agent reasoning"):
                    render_steps(steps)

        st.session_state["messages"].append(
            {"role": "assistant", "content": answer, "steps": steps}
        )

with eval_tab:
    eval_question = st.text_area("Evaluation question", height=90)
    reference = st.text_area("Reference answer (optional)", height=120)

    if st.button("Run RAGAS Evaluation", use_container_width=True):
        if "namespace" not in st.session_state:
            st.warning("Please upload and ingest a source first.")
            st.stop()
        if vector_db != st.session_state.get("vector_db"):
            st.warning("Please ingest the source into the selected vector database first.")
            st.stop()
        if not eval_question.strip():
            st.warning("Enter an evaluation question.")
            st.stop()

        with st.spinner("Running RAGAS evaluation…"):
            try:
                resp = requests.post(
                    f"{API}/evaluate",
                    json={
                        "question": eval_question,
                        "namespace": st.session_state["namespace"],
                        "vector_db": st.session_state["vector_db"],
                        "top_k": top_k,
                        "reference": reference.strip() or None,
                    },
                    timeout=180,
                )
                if not resp.ok:
                    st.error(response_detail(resp))
                else:
                    data = resp.json()
                    st.markdown("**Answer**")
                    st.markdown(data["answer"])
                    st.markdown("**Scores**")
                    st.json(data["scores"])
                    st.markdown(f"**Retrieval used:** {data['retrieval_used']}")
                    with st.expander("Retrieved contexts"):
                        for idx, context in enumerate(data["contexts"], start=1):
                            st.markdown(f"**Context {idx}**")
                            st.code(context[:1200], language="text")
            except requests.exceptions.ConnectionError:
                st.error("Backend not reachable. Run `uvicorn app:app --reload` in `/backend`.")
            except Exception as e:
                st.error(f"Error: {e}")

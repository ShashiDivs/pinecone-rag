import re

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from tools import search_web
from prompts import SYSTEM_PROMPT
from rag import get_retriever
from config import CHAT_MODEL


PIPELINE_LABEL = "Dense vector search + local BM25-style keyword search + hybrid weighted fusion + RRF + MMR"


def build_agent(namespace: str, vector_db: str, top_k: int):

    @tool
    def search_sources(query: str) -> str:
        """Search the ingested PDF, image, audio, or video for relevant information."""

        retriever = get_retriever(namespace, vector_db, top_k=top_k)
        return retriever.search(query)
    
    llm = ChatOpenAI(model=CHAT_MODEL)

    agent = create_react_agent(
        model=llm, 
        tools=[search_sources,search_web], 
        prompt=SYSTEM_PROMPT,
    )

    return agent

def run_agent(question: str, namespace: str, vector_db: str, top_k: int):
    agent = build_agent(namespace, vector_db, top_k)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})

    messages = result.get("messages", [])
    final_answer = messages[-1].content if messages else ""

    steps = []
    source_tool_output = ""
    for msg in messages:
        role = msg.__class__.__name__
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                steps.append({"type": "tool_call", "tool": tc["name"], "input": tc["args"]})
        elif role == "ToolMessage":
            steps.append({"type": "tool_result", "tool": msg.name, "output": msg.content})
            if msg.name == "search_sources":
                source_tool_output = msg.content

    if source_tool_output:
        if "Retrieval used" not in final_answer:
            final_answer = f"{final_answer}\n\nRetrieval used: {PIPELINE_LABEL}"

        if not re.search(r"\[C\d+\]", final_answer):
            citations = sorted(set(re.findall(r"\[C\d+\]", source_tool_output)))
            if citations:
                final_answer = f"{final_answer}\n\nCitations: {', '.join(citations[:5])}"

    return {"answer": final_answer, "steps": steps}

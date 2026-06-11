from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from tools import search_web
from prompts import SYSTEM_PROMPT
from rag import get_retriever
from config import CHAT_MODEL



def build_agent(namespace: str, vector_db: str):

    @tool
    def search_pdf(query: str) -> str:
        """Search the ingested PDF for information related to the query."""

        retriever = get_retriever(namespace, vector_db)
        return retriever.search(query)
    
    llm = ChatOpenAI(model=CHAT_MODEL)

    agent = create_react_agent(
        model=llm, 
        tools=[search_pdf,search_web], 
        prompt=SYSTEM_PROMPT,
    )

    return agent

def run_agent(question: str, namespace: str, vector_db: str):
    agent = build_agent(namespace, vector_db)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})

    messages = result.get("messages", [])
    final_answer = messages[-1].content if messages else ""

    steps = []
    for msg in messages:
        role = msg.__class__.__name__
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                steps.append({"type": "tool_call", "tool": tc["name"], "input": tc["args"]})
        elif role == "ToolMessage":
            steps.append({"type": "tool_result", "tool": msg.name, "output": msg.content})

    return {"answer": final_answer, "steps": steps}

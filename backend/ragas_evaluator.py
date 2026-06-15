import sys
import types
import math

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from agent import run_agent
from config import CHAT_MODEL, EMBEDDING_MODEL
from rag import get_retriever


def ensure_ragas_import_compatibility() -> None:
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return

    module = types.ModuleType(module_name)
    module.ChatVertexAI = object
    sys.modules[module_name] = module


def get_ragas_components(reference: str | None):
    ensure_ragas_import_compatibility()

    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    metrics = [faithfulness, answer_relevancy]
    if reference:
        metrics.extend([context_precision, context_recall, answer_correctness])

    llm = LangchainLLMWrapper(ChatOpenAI(model=CHAT_MODEL, temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=EMBEDDING_MODEL))
    return metrics, llm, embeddings


def result_to_dict(result) -> dict:
    if hasattr(result, "to_pandas"):
        data = result.to_pandas().iloc[0].to_dict()
    elif hasattr(result, "to_dict"):
        data = result.to_dict()
        data = {key: value[0] if isinstance(value, list) else value for key, value in data.items()}
    else:
        data = dict(result)

    cleaned = {}
    for key, value in data.items():
        if isinstance(value, float) and math.isnan(value):
            cleaned[key] = None
        elif hasattr(value, "item"):
            cleaned[key] = value.item()
        else:
            cleaned[key] = value
    return cleaned


def evaluate_rag(
    question: str,
    namespace: str,
    vector_db: str,
    top_k: int = 5,
    reference: str | None = None,
) -> dict:
    ensure_ragas_import_compatibility()
    from ragas import evaluate

    answer_result = run_agent(question, namespace, vector_db, top_k)
    retriever = get_retriever(namespace, vector_db, top_k=top_k)
    records = retriever.retrieve_records(question)
    contexts = [record["text"] for record in records]

    sample = {
        "user_input": question,
        "response": answer_result["answer"],
        "retrieved_contexts": contexts,
    }
    if reference:
        sample["reference"] = reference

    dataset = Dataset.from_list([sample])
    metrics, llm, embeddings = get_ragas_components(reference)
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
        show_progress=False,
    )

    return {
        "answer": answer_result["answer"],
        "contexts": contexts,
        "scores": result_to_dict(result),
        "metrics": [metric.name for metric in metrics],
        "retrieval_used": "Dense vector search + local BM25-style keyword search + hybrid weighted fusion + RRF + MMR",
    }

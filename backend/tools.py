from langchain_community.tools import TavilySearchResults
from requests import Response
from tavily import TavilyClient
from config import TAVILY_API_KEY

client = TavilyClient(api_key=TAVILY_API_KEY)



def search_web(query: str) -> str:
    """
    Search the web for information related to the query.
    Args:
        query: The query to search for.
    Returns:
        A string containing the answer and the results of the search.
    """
    response = client.search(
        query=query,
        max_results=5,
        search_depth="advanced",
        include_answer=True
    )

    answer = response.get("answer", "")
    results = response.get("results", [])

    parts = []
    if answer:
        parts.append(f"**Answer:** {answer}")
    if results:
        parts.append("**Results:**")
        for result in results:
            parts.append(f"**Title:** {result.get('title', '')}")
            parts.append(f"**Snippet:** {result.get('snippet', '')}")
            parts.append(f"**URL:** {result.get('url', '')}")
            parts.append("")
    return "\n\n".join(parts)
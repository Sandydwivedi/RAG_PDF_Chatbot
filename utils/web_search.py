import os
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def search_web(query: str, max_results: int = 5) -> str:
    """
    Tavily se web search karo — LLM optimized, best results.
    """
    try:
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
            include_answer=True        # direct answer bhi deta hai
        )

        # Direct answer agar mila
        direct_answer = response.get("answer", "")

        # Individual results
        results = response.get("results", [])

        formatted = ""

        if direct_answer:
            formatted += f"Direct Answer: {direct_answer}\n\n"

        for i, r in enumerate(results, 1):
            formatted += f"[Result {i}]\n"
            formatted += f"Title: {r.get('title', '')}\n"
            formatted += f"Source: {r.get('url', '')}\n"
            formatted += f"Content: {r.get('content', '')}\n\n"

        return formatted if formatted else "No results found."

    except Exception as e:
        return f"Web search failed: {str(e)}"
from pathlib import Path
import tomllib
from tavily import TavilyClient


def get_tavily_client():
    """Create a Tavily client using the stored API key."""

    project_root = Path(__file__).resolve().parent.parent

    secrets_path = project_root / ".streamlit" / "secrets.toml"

    with open(secrets_path, "rb") as file:
        secrets = tomllib.load(file)

    api_key = secrets.get("TAVILY_API_KEY")

    if not api_key:
        raise ValueError("TAVILY_API_KEY is missing.")

    return TavilyClient(api_key=api_key)


def search_evidence(query, max_results=5):
    """Search the web for sources related to a claim."""

    client = get_tavily_client()

    response = client.search(
        query=query,
        max_results=max_results,
        search_depth="basic"
    )

    return response.get("results", [])

if __name__ == "__main__":

    results = search_evidence(
        "How does plastic pollution affect marine life?"
    )

    for result in results:
        print("\nTitle:", result.get("title"))
        print("URL:", result.get("url"))
        print("Content:", result.get("content"))
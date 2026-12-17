
import json
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "research_data.json"


def search_research(query: str) -> dict[str, Any]:
    """Search the local research dataset; this does not query the internet."""
    if not isinstance(query, str):
        raise ValueError("Research query must be text.")

    query = query.strip()
    if not query or len(query) > 500:
        raise ValueError("Research query must contain between 1 and 500 characters.")

    with DATA_FILE.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError("Research data must contain a JSON list.")

    keywords = query.lower().split()
    results = []

    for record in records:
        searchable_text = (
            str(record.get("topic", ""))
            + " "
            + str(record.get("content", ""))
            + " "
            + str(record.get("type", ""))
        ).lower()

        if any(keyword in searchable_text for keyword in keywords):
            results.append(record)

    return {
        "query": query,
        "source": "local research dataset (not live internet research)",
        "total_results": len(results),
        "results": results
    }

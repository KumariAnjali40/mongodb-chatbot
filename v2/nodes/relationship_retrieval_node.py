import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # v2/

from state import ChatbotState

_GRAPH_PATH = Path(__file__).parent.parent.parent / "relationship_graph.json"
_GRAPH: list[dict] = json.loads(_GRAPH_PATH.read_text()) if _GRAPH_PATH.exists() else []

# Build a reverse lookup: collection → all its relationships (as source or target)
_BY_COLLECTION: dict[str, list[dict]] = {}
for _rel in _GRAPH:
    for _key in (_rel["from_collection"], _rel["to_collection"]):
        _BY_COLLECTION.setdefault(_key, []).append(_rel)


def relationship_retrieval_node(state: ChatbotState) -> ChatbotState:
    """
    LangGraph Node — Step 2 in the graph.
    Looks up all known relationships that involve any of the retrieved collections
    so the query generator can reason about joins.
    """
    collection_names = {col["collection"] for col in state["relevant_collections"]}

    seen: set[tuple] = set()
    relevant: list[dict] = []

    for name in collection_names:
        for rel in _BY_COLLECTION.get(name, []):
            key = (rel["from_collection"], rel["from_field"], rel["to_collection"])
            if key not in seen:
                seen.add(key)
                relevant.append(rel)

    print(f"\n[RelationshipRetrieval] Found {len(relevant)} relationships for retrieved collections:")
    for r in relevant:
        arr = " (array)" if r.get("is_array") else ""
        print(f"  {r['from_collection']}.{r['from_field']} → {r['to_collection']}._id{arr}")

    return {**state, "relevant_relationships": relevant}

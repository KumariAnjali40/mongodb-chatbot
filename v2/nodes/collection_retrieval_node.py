import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # mongo-chatbot/ (for retriever)
sys.path.insert(0, str(Path(__file__).parent.parent))         # v2/ — takes priority for state.py

from state import ChatbotState
from retriever import search_relevant_collections


def collection_retrieval_node(state: ChatbotState) -> ChatbotState:
    question = state["question"]
    print(f"\n[CollectionRetrieval] Question: {question}")

    relevant_collections = search_relevant_collections(question, k=7)

    print(f"[CollectionRetrieval] Found {len(relevant_collections)} relevant collections:")
    for col in relevant_collections:
        print(f"  → {col['collection']}: {col['description']}")

    return {**state, "relevant_collections": relevant_collections}

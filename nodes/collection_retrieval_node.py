from state import ChatbotState
from retriever import search_relevant_collections


def collection_retrieval_node(state: ChatbotState) -> ChatbotState:
    """
    LangGraph Node — Step 1 in the graph.
    Takes the user's question, searches Qdrant vector store,
    and returns the most relevant MongoDB collection metadata.
    """
    question = state["question"]

    print(f"\n[CollectionRetrieval] Question: {question}")

    relevant_collections = search_relevant_collections(question, k=7)

    print(f"[CollectionRetrieval] Found {len(relevant_collections)} relevant collections:")
    for col in relevant_collections:
        print(f"  → {col['collection']}: {col['description']}")

    return {
        **state,
        "relevant_collections": relevant_collections
    }

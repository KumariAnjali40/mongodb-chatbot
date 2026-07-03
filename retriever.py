"""
Reusable retriever — connects to the existing 'mongo_metadata' Qdrant collection
and returns the most relevant collection metadata for a given user question.
"""

from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from config import QDRANT_URL


COLLECTION_NAME = "mongo_metadata"


def get_vector_store() -> QdrantVectorStore:
    embedding_model = OllamaEmbeddings(model="nomic-embed-text")
    return QdrantVectorStore.from_existing_collection(
        embedding=embedding_model,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
    )


def search_relevant_collections(question: str, k: int = 5) -> list[dict]:
    """
    Given a user question, returns the top-k most relevant collection metadata.
    Each result has: collection, description, fields.
    """
    vector_store = get_vector_store()
    results = vector_store.similarity_search(question, k=k)

    collections = []
    for doc in results:
        collections.append({
            "collection": doc.metadata["collection"],
            "description": doc.metadata["description"],
            "fields": doc.metadata["fields"],
        })
    return collections


if __name__ == "__main__":
    # Quick test
    question = "show me all users who have completed KYC"
    results = search_relevant_collections(question)
    print(f"Question: {question}\n")
    print("Relevant collections:")
    for r in results:
        print(f"  - {r['collection']}: {r['description']}")
        print(f"    Fields: {', '.join(r['fields'][:8])}...")

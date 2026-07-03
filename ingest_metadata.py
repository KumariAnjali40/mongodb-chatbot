"""
Step 2 — Ingest metadata_collections.json into Qdrant vector store.
Run this ONCE to populate the 'mongo_metadata' collection in Qdrant.
"""

import json
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore


METADATA_PATH = "metadata_collections.json"
QDRANT_URL = "http://localhost:7333"
COLLECTION_NAME = "mongo_metadata"


def load_metadata() -> list[dict]:
    with open(METADATA_PATH, "r") as f:
        return json.load(f)


def build_documents(metadata: list[dict]) -> list[Document]:
    docs = []
    for item in metadata:
        collection = item["collection"]
        description = item.get("description", "")
        fields = item.get("fields", [])

        # Rich text combining all info — makes semantic search more accurate
        content = (
            f"Collection: {collection}\n"
            f"Description: {description}\n"
            f"Fields: {', '.join(fields)}"
        )

        docs.append(Document(
            page_content=content,
            metadata={
                "collection": collection,
                "file": item.get("file", ""),
                "description": description,
                "fields": fields,
            }
        ))
    return docs


def ingest():
    print("Loading metadata...")
    metadata = load_metadata()
    print(f"  {len(metadata)} collections found")

    print("Building documents...")
    documents = build_documents(metadata)

    print("Loading embedding model: nomic-embed-text (Ollama)")
    embedding_model = OllamaEmbeddings(model="nomic-embed-text")

    print(f"Ingesting into Qdrant collection '{COLLECTION_NAME}'...")
    vector_store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embedding_model,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        force_recreate=True,  # safe to re-run: drops and recreates the collection
    )

    print(f"Done — {len(documents)} vectors stored in '{COLLECTION_NAME}'")
    return vector_store


if __name__ == "__main__":
    ingest()

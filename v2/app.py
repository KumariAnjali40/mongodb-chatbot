import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent)) # mongo-chatbot/
sys.path.insert(0, str(Path(__file__).parent))        # v2/ — takes priority for state.py

from graph import graph


def chat(question: str) -> str:
    result = graph.invoke({
        "question": question,
        "relevant_collections": [],
        "relevant_relationships": [],
        "mongo_query": None,
        "is_valid": None,
        "validation_error": None,
        "query_result": None,
        "answer": None,
    })
    return result["answer"]


if __name__ == "__main__":
    print("MongoDB Chatbot v2 (Schema Knowledge Graph) — type 'exit' to quit\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() == "exit":
            break
        print(f"\nBot: {chat(question)}\n")

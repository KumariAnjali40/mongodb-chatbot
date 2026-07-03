from graph import graph


def chat(question: str) -> str:
    result = graph.invoke({
        "question": question,
        "relevant_collections": [],
        "mongo_query": None,
        "is_valid": None,
        "validation_error": None,
        "query_result": None,
        "answer": None,
    })
    return result["answer"]


if __name__ == "__main__":
    print("MongoDB Chatbot — type 'exit' to quit\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() == "exit":
            break
        answer = chat(question)
        print(f"\nBot: {answer}\n")

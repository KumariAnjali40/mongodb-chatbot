import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # mongo-chatbot/
sys.path.insert(0, str(Path(__file__).parent.parent))         # v2/

from langchain_ollama import ChatOllama
from state import ChatbotState
from config import OLLAMA_MODEL

llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)


def answer_node(state: ChatbotState) -> ChatbotState:
    """
    LangGraph Node — Step 6 in the graph.
    Converts query results (or errors) into a natural language answer.
    """
    question = state["question"]
    query_result = state.get("query_result")
    validation_error = state.get("validation_error")

    # Case 1: query was blocked by validator
    if validation_error and not state.get("is_valid"):
        print("\n[AnswerNode] Responding with validation error.")
        return {**state, "answer": f"I couldn't run that query safely. Reason: {validation_error}"}

    # Case 2: executor returned an error message already set in answer
    if state.get("answer"):
        return state

    print(f"\n[AnswerNode] Summarizing {len(query_result) if isinstance(query_result, list) else query_result} result(s) for question: {question}")

    if isinstance(query_result, list) and len(query_result) == 0:
        result_text = "No matching documents found."
    elif isinstance(query_result, int):
        result_text = f"Count: {query_result}"
    else:
        result_text = json.dumps(query_result, indent=2, default=str)[:3000]

    prompt = f"""You are a helpful data assistant. Answer the user's question based on the MongoDB query results below.

Question: {question}

Query Results:
{result_text}

Instructions:
- Answer in 2–4 clear sentences
- Include specific values from the results (names, amounts, dates, counts)
- If results are empty, say so clearly
- Do not mention "MongoDB", "query", or technical details"""

    response = llm.invoke(prompt)
    answer = response.content.strip()
    print(f"[AnswerNode] Answer: {answer}")
    return {**state, "answer": answer}

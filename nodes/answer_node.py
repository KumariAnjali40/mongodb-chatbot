import json
from langchain_ollama import ChatOllama
from state import ChatbotState
from config import OLLAMA_MODEL


llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)


def _format_results(result) -> str:
    if result is None:
        return "No results."
    if isinstance(result, int):
        return str(result)
    if isinstance(result, list):
        if not result:
            return "No documents found."
        return json.dumps(result[:5], indent=2, default=str)
    return str(result)


def answer_node(state: ChatbotState) -> ChatbotState:
    """
    LangGraph Node — Final step in the graph.
    Converts raw MongoDB results (or validation errors)
    into a clear, natural language answer for the user.
    """
    question = state["question"]

    # ── Case 1: query was blocked by validator ─────────────────────────
    if not state.get("is_valid"):
        error = state.get("validation_error", "Query could not be executed.")
        print(f"\n[AnswerNode] Responding with validation error.")
        return {
            **state,
            "answer": f"I couldn't run that query safely. Reason: {error}"
        }

    # ── Case 2: executor itself failed ────────────────────────────────
    if state.get("answer"):
        print(f"\n[AnswerNode] Executor already set an error answer, skipping LLM.")
        return state

    # ── Case 3: summarize real results ────────────────────────────────
    query_result = state.get("query_result")
    result_preview = _format_results(query_result)

    total = query_result if isinstance(query_result, int) else len(query_result or [])

    print(f"\n[AnswerNode] Summarizing {total} result(s) for question: {question}")

    prompt = f"""You are a helpful data assistant. Answer the user's question in clear, plain English
based only on the MongoDB query results below. Be concise (2-4 sentences max).
If results are empty, say no data was found.

Question: {question}

Query Results:
{result_preview}

Answer:"""

    response = llm.invoke(prompt)
    answer = response.content.strip()

    print(f"[AnswerNode] Answer: {answer}")

    return {
        **state,
        "answer": answer
    }

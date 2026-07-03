from langgraph.graph import StateGraph, START, END
from state import ChatbotState
from nodes.collection_retrieval_node import collection_retrieval_node
from nodes.query_generator_node import query_generator_node
from nodes.query_validation_node import query_validation_node
from nodes.query_executor_node import query_executor_node
from nodes.answer_node import answer_node


def route_after_validation(state: ChatbotState) -> str:
    if state.get("is_valid"):
        return "valid"
    return "invalid"


builder = StateGraph(ChatbotState)

# Node 1: find relevant collections from Qdrant
builder.add_node("collection_retrieval", collection_retrieval_node)

# Node 2: generate MongoDB query using LLM
builder.add_node("query_generator", query_generator_node)

# Node 3: validate the query before execution
builder.add_node("query_validation", query_validation_node)

# Node 4: execute the validated query against MongoDB
builder.add_node("query_executor", query_executor_node)

# Node 5: convert results to natural language
builder.add_node("answer", answer_node)

# Edges
builder.add_edge(START, "collection_retrieval")
builder.add_edge("collection_retrieval", "query_generator")
builder.add_edge("query_generator", "query_validation")

# Conditional: valid → executor → answer | invalid → answer directly
builder.add_conditional_edges(
    "query_validation",
    route_after_validation,
    {
        "valid": "query_executor",
        "invalid": "answer",
    }
)

builder.add_edge("query_executor", "answer")
builder.add_edge("answer", END)

graph = builder.compile()

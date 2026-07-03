import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent)) # mongo-chatbot/
sys.path.insert(0, str(Path(__file__).parent))        # v2/ — takes priority for state.py

from langgraph.graph import StateGraph, START, END
from state import ChatbotState
from nodes.collection_retrieval_node import collection_retrieval_node
from nodes.relationship_retrieval_node import relationship_retrieval_node
from nodes.query_generator_node import query_generator_node
from nodes.query_validation_node import query_validation_node
from nodes.query_executor_node import query_executor_node
from nodes.answer_node import answer_node


def route_after_validation(state: ChatbotState) -> str:
    return "valid" if state.get("is_valid") else "invalid"


builder = StateGraph(ChatbotState)

builder.add_node("collection_retrieval", collection_retrieval_node)
builder.add_node("relationship_retrieval", relationship_retrieval_node)
builder.add_node("query_generator", query_generator_node)
builder.add_node("query_validation", query_validation_node)
builder.add_node("query_executor", query_executor_node)
builder.add_node("answer", answer_node)

# Graph flow:
# START → collection_retrieval → relationship_retrieval → query_generator
#       → query_validation → (valid → query_executor → answer | invalid → answer) → END
builder.add_edge(START, "collection_retrieval")
builder.add_edge("collection_retrieval", "relationship_retrieval")
builder.add_edge("relationship_retrieval", "query_generator")
builder.add_edge("query_generator", "query_validation")

builder.add_conditional_edges(
    "query_validation",
    route_after_validation,
    {"valid": "query_executor", "invalid": "answer"},
)

builder.add_edge("query_executor", "answer")
builder.add_edge("answer", END)

graph = builder.compile()

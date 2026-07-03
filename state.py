from typing import Optional
from typing_extensions import TypedDict


class ChatbotState(TypedDict):
    question: str                          # user's original question
    relevant_collections: list[dict]       # filled by collection_retrieval_node
    mongo_query: Optional[dict]            # filled by query_generator_node
    is_valid: Optional[bool]               # filled by query_validation_node
    validation_error: Optional[str]        # filled by query_validation_node
    query_result: Optional[list | int]     # filled by query_executor_node
    answer: Optional[str]                  # filled by answer_node

from typing import Optional
from typing_extensions import TypedDict


class ChatbotState(TypedDict):
    question: str
    relevant_collections: list[dict]
    relevant_relationships: list[dict]
    mongo_query: Optional[dict]
    is_valid: Optional[bool]
    validation_error: Optional[str]
    query_result: Optional[list | int]
    answer: Optional[str]

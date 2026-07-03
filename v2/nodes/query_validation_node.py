import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # mongo-chatbot/
sys.path.insert(0, str(Path(__file__).parent.parent))         # v2/

from state import ChatbotState

ALLOWED_OPERATIONS = {"find", "count_documents", "aggregate"}
DANGEROUS_OPERATORS = {"$where", "$function", "$accumulator"}
ALLOWED_PIPELINE_STAGES = {
    "$match", "$group", "$sort", "$limit", "$skip",
    "$project", "$count", "$unwind", "$lookup",
    "$addFields", "$replaceRoot", "$sortByCount", "$set",
}
MAX_LIMIT = 100

_METADATA_PATH = Path(__file__).parent.parent.parent / "metadata_collections.json"

def _load_all_collection_names() -> tuple[set[str], dict[str, str]]:
    with open(_METADATA_PATH) as f:
        metadata = json.load(f)
    names = {item["collection"] for item in metadata}
    lower_map = {item["collection"].lower(): item["collection"] for item in metadata}
    return names, lower_map

ALL_KNOWN_COLLECTIONS, _LOWER_TO_CANONICAL = _load_all_collection_names()


def _check_operation(query: dict) -> str | None:
    operation = query.get("operation")
    if not operation:
        return "Missing 'operation' field in query."
    if operation not in ALLOWED_OPERATIONS:
        return f"Operation '{operation}' is not allowed. Allowed: {ALLOWED_OPERATIONS}"
    return None


def _check_collection(query: dict) -> tuple[str | None, dict]:
    collection = query.get("collection")
    if not collection:
        return "Missing 'collection' field in query.", query
    if collection in ALL_KNOWN_COLLECTIONS:
        return None, query
    canonical = _LOWER_TO_CANONICAL.get(collection.lower())
    if canonical:
        return None, {**query, "collection": canonical}
    close = [c for c in ALL_KNOWN_COLLECTIONS if collection.lower() in c.lower() or c.lower() in collection.lower()]
    hint = f" Did you mean: {close[:3]}?" if close else ""
    return f"Collection '{collection}' not found in metadata.{hint}", query


def _check_dangerous_operators(obj, path: str = "") -> str | None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in DANGEROUS_OPERATORS:
                return f"Dangerous operator '{key}' found at '{path}'. Blocked."
            error = _check_dangerous_operators(value, path=f"{path}.{key}")
            if error:
                return error
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            error = _check_dangerous_operators(item, path=f"{path}[{i}]")
            if error:
                return error
    return None


def _check_pipeline_stages(query: dict) -> str | None:
    pipeline = query.get("pipeline", [])
    if not isinstance(pipeline, list):
        return "'pipeline' must be a list."
    for stage in pipeline:
        if not isinstance(stage, dict):
            return f"Each pipeline stage must be a dict, got: {type(stage)}"
        for stage_key in stage.keys():
            if stage_key not in ALLOWED_PIPELINE_STAGES:
                return f"Pipeline stage '{stage_key}' is not allowed. Allowed: {ALLOWED_PIPELINE_STAGES}"
    return None


def _enforce_limit(query: dict) -> dict:
    if query.get("operation") == "find":
        query["limit"] = min(int(query.get("limit", MAX_LIMIT)), MAX_LIMIT)
    return query


def query_validation_node(state: ChatbotState) -> ChatbotState:
    mongo_query = state.get("mongo_query")

    print(f"\n[QueryValidation] Validating query: {json.dumps(mongo_query, indent=2)}")

    if not mongo_query:
        return {**state, "is_valid": False, "validation_error": "No query was generated."}

    error = _check_operation(mongo_query)
    if error:
        print(f"[QueryValidation] BLOCKED — {error}")
        return {**state, "is_valid": False, "validation_error": error}

    col_error, mongo_query = _check_collection(mongo_query)
    if col_error:
        print(f"[QueryValidation] BLOCKED — {col_error}")
        return {**state, "is_valid": False, "validation_error": col_error}

    for error in [_check_dangerous_operators(mongo_query), _check_pipeline_stages(mongo_query)]:
        if error:
            print(f"[QueryValidation] BLOCKED — {error}")
            return {**state, "is_valid": False, "validation_error": error}

    safe_query = _enforce_limit(dict(mongo_query))
    print("[QueryValidation] PASSED — query is safe to execute.")
    return {**state, "mongo_query": safe_query, "is_valid": True, "validation_error": None}

import sys
import json
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # mongo-chatbot/
sys.path.insert(0, str(Path(__file__).parent.parent))         # v2/

from bson import ObjectId
from pymongo import MongoClient
from state import ChatbotState
from config import MONGO_URI, DB_NAME

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

_MAP_PATH = Path(__file__).parent.parent.parent / "collection_name_map.json"
_COLLECTION_MAP: dict[str, str] = json.loads(_MAP_PATH.read_text())

_HEX_CHARS = set("0123456789abcdefABCDEF")


def _is_object_id(value: str) -> bool:
    return len(value) == 24 and all(c in _HEX_CHARS for c in value)


def _resolve_object_ids(obj):
    """Recursively convert any 24-char hex string to ObjectId."""
    if isinstance(obj, dict):
        return {k: _resolve_object_ids(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_object_ids(i) for i in obj]
    if isinstance(obj, str) and _is_object_id(obj):
        try:
            return ObjectId(obj)
        except Exception:
            return obj
    return obj


def _serialize(obj):
    if isinstance(obj, ObjectId):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize(i) for i in obj]
    return obj


def _clean_projection(projection: dict) -> dict:
    if not projection:
        return {}
    inclusions = {k: v for k, v in projection.items() if v == 1}
    exclusions = {k: v for k, v in projection.items() if v == 0}
    if inclusions and exclusions:
        return inclusions
    return projection


def _resolve_collection_name(name: str) -> str:
    actual_names = db.list_collection_names()
    name_lower = name.lower()

    if name in actual_names:
        return name
    if name in _COLLECTION_MAP:
        resolved = _COLLECTION_MAP[name]
        if resolved in actual_names:
            print(f"[QueryExecutor] Resolved '{name}' → '{resolved}' (collection map)")
            return resolved
    for key, val in _COLLECTION_MAP.items():
        if key.lower() == name_lower and val in actual_names:
            print(f"[QueryExecutor] Resolved '{name}' → '{val}' (map case-insensitive)")
            return val
    matches = [a for a in actual_names if a.lower() == name_lower]
    if len(matches) == 1:
        print(f"[QueryExecutor] Resolved '{name}' → '{matches[0]}' (live DB case-insensitive)")
        return matches[0]
    if len(matches) > 1:
        print(f"[QueryExecutor] Multiple matches for '{name}': {matches} — using first")
        return matches[0]
    print(f"[QueryExecutor] WARNING: No match found for '{name}', using as-is")
    return name


def _execute(query: dict):
    collection_name = _resolve_collection_name(query.get("collection"))
    operation = query.get("operation")
    col = db[collection_name]

    if operation == "count_documents":
        f = _resolve_object_ids(query.get("filter", {}))
        result = col.count_documents(f)
        query_str = f'db.{collection_name}.count_documents({json.dumps(f, default=str)})'
        return result, query_str

    elif operation == "find":
        f = _resolve_object_ids(query.get("filter", {}))
        p = _clean_projection(query.get("projection", {}))
        limit = int(query.get("limit", 10))
        sort = query.get("sort", {})
        cursor = col.find(f, p)
        if sort:
            cursor = cursor.sort(list(sort.items()))
        cursor = cursor.limit(limit)
        docs = [_serialize(d) for d in cursor]
        query_str = f'db.{collection_name}.find({json.dumps(f, default=str)}).limit({limit})'
        return docs, query_str

    elif operation == "aggregate":
        pipeline = _resolve_object_ids(query.get("pipeline", []))
        filter_clause = _resolve_object_ids(query.get("filter", {}))
        if filter_clause:
            pipeline = [{"$match": filter_clause}] + pipeline
        docs = [_serialize(d) for d in col.aggregate(pipeline)]
        query_str = f'db.{collection_name}.aggregate([...])'
        return docs, query_str

    raise ValueError(f"Unsupported operation: {operation}")


def query_executor_node(state: ChatbotState) -> ChatbotState:
    mongo_query = state.get("mongo_query")
    print(f"\n[QueryExecutor] Executing on collection: {mongo_query.get('collection')}")

    try:
        result, query_str = _execute(mongo_query)
        if isinstance(result, list):
            print(f"[QueryExecutor] Returned {len(result)} documents.")
        else:
            print(f"[QueryExecutor] Count result: {result}")
        return {**state, "query_result": result, "answer": None}
    except Exception as e:
        print(f"[QueryExecutor] ERROR: {e}")
        return {**state, "query_result": None, "answer": f"Failed to execute query: {str(e)}"}

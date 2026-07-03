import json
from datetime import datetime
from pathlib import Path
from bson import ObjectId
from pymongo import MongoClient
from state import ChatbotState
from config import MONGO_URI, DB_NAME


client = MongoClient(MONGO_URI)
db = client[DB_NAME]

# Load the precise model_name → actual_collection map generated from Mongoose model files
_MAP_PATH = Path(__file__).parent.parent / "collection_name_map.json"
_COLLECTION_MAP: dict[str, str] = json.loads(_MAP_PATH.read_text())


def _serialize(obj):
    """Recursively convert MongoDB types to JSON-safe types."""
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
    """MongoDB doesn't allow mixing include/exclude (except _id). Keep inclusions only."""
    if not projection:
        return {}
    inclusions = {k: v for k, v in projection.items() if v == 1}
    exclusions = {k: v for k, v in projection.items() if v == 0}
    if inclusions and exclusions:
        return inclusions
    return projection


_HEX_CHARS = set("0123456789abcdefABCDEF")

def _is_object_id(value: str) -> bool:
    return len(value) == 24 and all(c in _HEX_CHARS for c in value)


def _resolve_object_ids(obj):
    """
    Recursively convert any 24-char hex string to ObjectId.
    Covers _id, userId, creatorId, user, and any other ObjectId reference field.
    """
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


def _resolve_collection_name(name: str) -> str:
    """
    Resolve metadata collection name → actual MongoDB collection name.
    Priority:
      1. Exact match in live MongoDB collections  (most reliable — avoids wrong-case hits)
      2. Exact key in collection_name_map.json    (Mongoose-derived map)
      3. Case-insensitive scan of the map
      4. Case-insensitive live DB scan            (last resort)
      5. Original name as fallback
    """
    actual_names = db.list_collection_names()
    name_lower = name.lower()

    # 1. Exact match in live DB — trust this above everything else
    if name in actual_names:
        return name

    # 2. Exact key match in the generated map
    if name in _COLLECTION_MAP:
        resolved = _COLLECTION_MAP[name]
        print(f"[QueryExecutor] Resolved '{name}' → '{resolved}' (collection map)")
        # verify the resolved name actually exists in DB
        if resolved in actual_names:
            return resolved

    # 3. Case-insensitive match in the map
    for key, val in _COLLECTION_MAP.items():
        if key.lower() == name_lower:
            if val in actual_names:
                print(f"[QueryExecutor] Resolved '{name}' → '{val}' (map case-insensitive)")
                return val

    # 4. Case-insensitive live DB scan — only if nothing else matched
    matches = [a for a in actual_names if a.lower() == name_lower]
    if len(matches) == 1:
        print(f"[QueryExecutor] Resolved '{name}' → '{matches[0]}' (live DB case-insensitive)")
        return matches[0]
    if len(matches) > 1:
        # Multiple case variants exist — prefer the one with matching casing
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
        # If LLM put a filter outside the pipeline, prepend it as $match
        filter_clause = _resolve_object_ids(query.get("filter", {}))
        if filter_clause:
            pipeline = [{"$match": filter_clause}] + pipeline
        docs = [_serialize(d) for d in col.aggregate(pipeline)]
        query_str = f'db.{collection_name}.aggregate([...])'
        return docs, query_str

    raise ValueError(f"Unsupported operation: {operation}")


def query_executor_node(state: ChatbotState) -> ChatbotState:
    """
    LangGraph Node — Step 4 in the graph.
    Executes the validated pymongo query against MongoDB
    and stores the raw results in state.
    """
    mongo_query = state.get("mongo_query")

    print(f"\n[QueryExecutor] Executing on collection: {mongo_query.get('collection')}")

    try:
        result, query_str = _execute(mongo_query)

        if isinstance(result, list):
            print(f"[QueryExecutor] Returned {len(result)} documents.")
        else:
            print(f"[QueryExecutor] Count result: {result}")

        return {
            **state,
            "query_result": result,
            "answer": None,     # will be filled by answer_node
        }

    except Exception as e:
        print(f"[QueryExecutor] ERROR: {e}")
        return {
            **state,
            "query_result": None,
            "answer": f"Failed to execute query: {str(e)}"
        }

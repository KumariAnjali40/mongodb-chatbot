"""
Reads every Mongoose model file from Megatron-Backend-Service and extracts
ObjectId ref relationships to build a Schema Knowledge Graph.

Relationship format:
  { "from_collection": "wallets", "from_field": "user",
    "to_model": "User", "to_collection": "Users", "is_array": false }

Run once:  python generate_relationship_graph.py
Output:    relationship_graph.json
"""

import json
import re
from pathlib import Path

MODELS_DIR = Path("/Users/anjalikumari/Desktop/Megatron-Backend-Service/db/models")
COLLECTION_MAP_FILE = Path(__file__).parent / "collection_name_map.json"
OUTPUT_FILE = Path(__file__).parent / "relationship_graph.json"

with open(COLLECTION_MAP_FILE) as f:
    MODEL_TO_COLLECTION: dict[str, str] = json.load(f)

# Some model files use alias names in ref: that differ from the registered model name.
REF_ALIASES: dict[str, str] = {
    "UserModel": "User",
}


def get_collection(model_name: str) -> str:
    model_name = REF_ALIASES.get(model_name, model_name)
    if model_name in MODEL_TO_COLLECTION:
        return MODEL_TO_COLLECTION[model_name]
    lower = model_name.lower()
    return lower if lower.endswith("s") else lower + "s"


def get_model_name(content: str) -> str | None:
    m = re.search(r'\.model\(\s*["\']([^"\']+)["\']', content)
    return m.group(1) if m else None


def extract_refs(content: str) -> list[tuple[str, str, bool]]:
    """
    Returns list of (field_name, ref_model, is_array).
    Strategy: for every `ref: "ModelName"` occurrence, look back ≤500 chars
    for the nearest field definition and confirm ObjectId is in the same window.
    """
    results = []

    for ref_match in re.finditer(r'\bref\s*:\s*["\'](\w+)["\']', content):
        ref_model = ref_match.group(1)
        ref_pos = ref_match.start()

        # Window: 500 chars before + 200 chars after (covers split type/ref ordering)
        window_start = max(0, ref_pos - 500)
        window = content[window_start : ref_pos + 200]

        # Must contain ObjectId in the window
        if "ObjectId" not in window:
            continue

        # Find all `word: [{` or `word: {` in the lookback portion
        lookback = content[window_start:ref_pos]
        field_matches = list(re.finditer(r'(\w+)\s*:\s*(\[?\{)', lookback))
        if not field_matches:
            continue

        last = field_matches[-1]
        field_name = last.group(1)
        is_array = "[" in last.group(2)

        # Skip if it looks like a schema/model definition rather than a field
        if field_name in {"type", "default", "Schema", "mongoose", "module", "exports"}:
            continue

        results.append((field_name, ref_model, is_array))

    return results


relationships: list[dict] = []
seen: set[tuple] = set()

for js_file in sorted(MODELS_DIR.rglob("*.js")):
    try:
        content = js_file.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue

    from_model = get_model_name(content)
    if not from_model:
        continue

    from_collection = get_collection(from_model)

    for field_name, ref_model, is_array in extract_refs(content):
        canonical_model = REF_ALIASES.get(ref_model, ref_model)
        to_collection = get_collection(canonical_model)
        key = (from_collection, field_name, to_collection)
        if key in seen:
            continue
        seen.add(key)
        rel = {
            "from_collection": from_collection,
            "from_field": field_name,
            "to_model": canonical_model,
            "to_collection": to_collection,
            "is_array": is_array,
        }
        relationships.append(rel)
        print(f"  {from_collection}.{field_name} {'→[]' if is_array else '→  '} {to_collection}")

OUTPUT_FILE.write_text(json.dumps(relationships, indent=2))
print(f"\nSaved {len(relationships)} relationships → {OUTPUT_FILE}")

"""
Reads every Mongoose model file from Megatron-Backend-Service and builds
a mapping: metadata_collection_name → actual_mongodb_collection_name.

Rules (same as Mongoose):
  - If model() is called with a 3rd argument → that IS the collection name (explicit)
  - If no 3rd argument → Mongoose default: lowercase(model_name) + 's'
    (unless already ends in 's', then just lowercase)

Run once: python generate_collection_map.py
Output:   collection_name_map.json
"""

import json
import re
from pathlib import Path

MODELS_DIR = Path("/Users/anjalikumari/Desktop/Megatron-Backend-Service/db/models")
OUTPUT_FILE = Path("collection_name_map.json")


def mongoose_default(model_name: str) -> str:
    name = model_name.lower()
    return name if name.endswith("s") else name + "s"


def extract_models(js_content: str) -> list[tuple[str, str | None]]:
    """
    Find all .model("Name", schema) and .model("Name", schema, "collection") calls.
    Returns list of (model_name, explicit_collection_or_None).
    """
    pattern = r'\.model\(\s*["\']([^"\']+)["\']\s*,\s*[^,)]+(?:,\s*["\']([^"\']+)["\'])?\s*\)'
    return [
        (m[0], m[1] if m[1] else None)
        for m in re.findall(pattern, js_content)
    ]


mapping: dict[str, str] = {}

for js_file in sorted(MODELS_DIR.rglob("*.js")):
    try:
        content = js_file.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue

    for model_name, explicit in extract_models(content):
        actual = explicit if explicit else mongoose_default(model_name)
        mapping[model_name] = actual
        print(f"  {model_name:45s} → {actual}")

OUTPUT_FILE.write_text(json.dumps(mapping, indent=2))
print(f"\nSaved {len(mapping)} mappings to {OUTPUT_FILE}")

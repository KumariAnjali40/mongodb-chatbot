import sys
import json
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # mongo-chatbot/
sys.path.insert(0, str(Path(__file__).parent.parent))         # v2/

from langchain_ollama import ChatOllama
from state import ChatbotState
from config import OLLAMA_MODEL


llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)


def _build_schema_context(relevant_collections: list[dict]) -> str:
    lines = []
    for col in relevant_collections:
        fields = ", ".join(col["fields"][:30])
        lines.append(
            f"Collection: {col['collection']}\n"
            f"Description: {col['description']}\n"
            f"Fields: {fields}\n"
        )
    return "\n".join(lines)


def _build_relationship_context(relationships: list[dict]) -> str:
    if not relationships:
        return "  (none)"
    lines = []
    for r in relationships:
        arr = " [array]" if r.get("is_array") else ""
        lines.append(
            f"  {r['from_collection']}.{r['from_field']} → {r['to_collection']}._id{arr}"
        )
    return "\n".join(lines)


def _exact_collection_names(relevant_collections: list[dict]) -> str:
    return ", ".join(f'"{col["collection"]}"' for col in relevant_collections)


def _parse_query(response_text: str) -> dict:
    match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if not match:
        raise ValueError("LLM did not return a valid JSON query.")
    return json.loads(match.group())


def query_generator_node(state: ChatbotState) -> ChatbotState:
    """
    LangGraph Node — Step 3 in the graph.
    Uses the relevant collections AND their relationships to generate a
    pymongo-compatible query. Can generate $lookup aggregations for joins.
    """
    question = state["question"]
    relevant_collections = state["relevant_collections"]
    relevant_relationships = state.get("relevant_relationships", [])

    print(f"\n[QueryGenerator] Generating query for: {question}")

    schema_context = _build_schema_context(relevant_collections)
    relationship_context = _build_relationship_context(relevant_relationships)
    exact_names = _exact_collection_names(relevant_collections)

    prompt = f"""You are a MongoDB query expert. Generate a valid pymongo query as a JSON object.

Schema of relevant collections:
{schema_context}

Known collection relationships (use for $lookup joins when needed):
{relationship_context}

CRITICAL RULES:
- The "collection" field MUST be EXACTLY one of these names (copy-paste exactly, no changes): {exact_names}
- Only use operations: find, count_documents, aggregate
- NEVER use insert, update, delete, drop
- For date filters use ISO format: "2026-01-01T00:00:00"
- When filtering by _id or any ObjectId field, use the string value as-is — the system converts it to ObjectId automatically
- ALWAYS use field names from the "Fields" list above — never invent field names
- If the question mentions a 24-character hex user ID, put it as the FIRST filter: {{"userId": "the-id"}} or {{"user": "the-id"}} or {{"_id": "the-id"}} depending on the collection's fields
- For the Wallet collection, the user reference field is "user" (not "userId")
- Use $lookup in aggregate pipeline when you need data from 2 collections
- Return ONLY a valid JSON object, no explanation, no markdown

Output format:
{{
  "collection": "ExactCollectionName",
  "operation": "find | count_documents | aggregate",
  "filter": {{}},
  "projection": {{}},
  "sort": {{}},
  "limit": 10,
  "pipeline": []
}}

Examples:
Q: How many users are there?
A: {{"collection": "Users", "operation": "count_documents", "filter": {{}}}}

Q: What is the total earning of user 68257d8b9a3a01832797b147?
A: {{"collection": "Wallet", "operation": "find", "filter": {{"user": "68257d8b9a3a01832797b147"}}, "projection": {{"totalEarnings": 1, "withdrawableBalance": 1}}, "limit": 1}}

Q: When will the cosmo subscription of user 6835c857e8754a98b07268a2 expire?
A: {{"collection": "cosmosubscribers", "operation": "find", "filter": {{"userId": "6835c857e8754a98b07268a2"}}, "projection": {{"subscriptionExpiredAt": 1, "status": 1}}, "limit": 1}}

Q: Why is user 6835c857e8754a98b07268a2 not able to access pro features?
A: {{"collection": "UserAppSettings", "operation": "find", "filter": {{"userId": "6835c857e8754a98b07268a2"}}, "projection": {{"apps": 1}}, "limit": 1}}

Q: Show me user details and their wallet balance for user 68257d8b9a3a01832797b147
A: {{"collection": "Wallet", "operation": "aggregate", "pipeline": [{{"$match": {{"user": "68257d8b9a3a01832797b147"}}}}, {{"$lookup": {{"from": "Users", "localField": "user", "foreignField": "_id", "as": "userDetails"}}}}, {{"$project": {{"totalEarnings": 1, "withdrawableBalance": 1, "userDetails.Email": 1, "userDetails.firstname": 1}}}}]}}

Question: {question}
JSON:"""

    response = llm.invoke(prompt)
    response_text = response.content

    print(f"[QueryGenerator] Raw LLM response: {response_text[:200]}...")

    mongo_query = _parse_query(response_text)

    print(f"[QueryGenerator] Generated query: {json.dumps(mongo_query, indent=2)}")

    return {**state, "mongo_query": mongo_query}

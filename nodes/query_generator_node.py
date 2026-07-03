import json
import re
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


def _exact_collection_names(relevant_collections: list[dict]) -> str:
    """Returns a strict list of allowed collection names for the prompt."""
    return ", ".join(f'"{col["collection"]}"' for col in relevant_collections)


def _parse_query(response_text: str) -> dict:
    # Extract JSON object from LLM response
    match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if not match:
        raise ValueError("LLM did not return a valid JSON query.")
    return json.loads(match.group())


def query_generator_node(state: ChatbotState) -> ChatbotState:
    """
    LangGraph Node — Step 2 in the graph.
    Uses the relevant collections from Qdrant + user question
    to generate a pymongo-compatible query via LLM.
    """
    question = state["question"]
    relevant_collections = state["relevant_collections"]

    print(f"\n[QueryGenerator] Generating query for: {question}")

    schema_context = _build_schema_context(relevant_collections)
    exact_names = _exact_collection_names(relevant_collections)

    prompt = f"""You are a MongoDB query expert. Generate a valid pymongo query as a JSON object.

Schema of relevant collections:
{schema_context}

CRITICAL RULES:
- The "collection" field MUST be EXACTLY one of these names (copy-paste exactly, no changes): {exact_names}
- Only use operations: find, count_documents, aggregate
- NEVER use insert, update, delete, drop
- For date filters use ISO format: "2026-01-01T00:00:00"
- When filtering by _id or any ObjectId field, use the string value as-is — the system converts it to ObjectId automatically
- ALWAYS use field names from the "Fields" list in the schema above — never guess field names
- For the Wallet collection, the user reference field is "user" (not "userId")
- **MOST IMPORTANT**: If the question mentions a 24-character hex user ID, you MUST include it as the FIRST filter condition (e.g. {{"userId": "the-id-here"}}). Never filter by date or other fields when looking up a specific user — always filter by the user ID first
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

Examples (use EXACT collection names from the list above):
Q: How many users are there?
A: {{"collection": "Users", "operation": "count_documents", "filter": {{}}}}

Q: Show top 5 creators by email
A: {{"collection": "Users", "operation": "find", "filter": {{"isCreator": true}}, "projection": {{"Email": 1, "firstname": 1, "lastname": 1}}, "limit": 5}}

Q: Total earnings of all creators
A: {{"collection": "Wallet", "operation": "aggregate", "pipeline": [{{"$group": {{"_id": null, "totalEarnings": {{"$sum": "$totalEarnings"}}}}}}]}}

Q: What is the total earning of user 68257d8b9a3a01832797b147?
A: {{"collection": "Wallet", "operation": "find", "filter": {{"user": "68257d8b9a3a01832797b147"}}, "projection": {{"totalEarnings": 1, "totalRefundedAmount": 1, "withdrawableBalance": 1}}, "limit": 1}}

Q: What is the email of user with id 68257d8b9a3a01832797b147?
A: {{"collection": "Users", "operation": "find", "filter": {{"_id": "68257d8b9a3a01832797b147"}}, "projection": {{"Email": 1, "firstname": 1, "lastname": 1}}, "limit": 1}}

Q: When will the cosmo subscription of user 6835c857e8754a98b07268a2 expire?
A: {{"collection": "cosmosubscribers", "operation": "find", "filter": {{"userId": "6835c857e8754a98b07268a2"}}, "projection": {{"subscriptionExpiredAt": 1, "status": 1, "subscriptionRenewedAt": 1}}, "limit": 1}}

Q: Why is user 6835c857e8754a98b07268a2 not able to access pro features?
A: {{"collection": "UserAppSettings", "operation": "find", "filter": {{"userId": "6835c857e8754a98b07268a2"}}, "projection": {{"apps": 1}}, "limit": 1}}

Question: {question}
JSON:"""

    response = llm.invoke(prompt)
    response_text = response.content

    print(f"[QueryGenerator] Raw LLM response: {response_text[:200]}...")

    mongo_query = _parse_query(response_text)

    print(f"[QueryGenerator] Generated query: {json.dumps(mongo_query, indent=2)}")

    return {
        **state,
        "mongo_query": mongo_query
    }

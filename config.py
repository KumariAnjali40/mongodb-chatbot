from dotenv import load_dotenv
import os

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:7333")

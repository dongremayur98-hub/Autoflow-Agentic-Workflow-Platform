import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]
TOOL_TIMEOUT_SECONDS: float = float(os.getenv("TOOL_TIMEOUT_SECONDS", "30"))
TOOL_MAX_OUTPUT_BYTES: int = int(os.getenv("TOOL_MAX_OUTPUT_BYTES", "50000"))
APPROVAL_TTL_SECONDS: float = float(os.getenv("APPROVAL_TTL_SECONDS", "86400"))
DB_POOL_SIZE: int = int(os.getenv("DB_POOL_SIZE", "5"))
LEASE_TTL_SECONDS: float = float(os.getenv("LEASE_TTL_SECONDS", "30"))
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

llm = init_chat_model(os.environ["LLM_MODEL"], timeout=LLM_TIMEOUT_SECONDS)

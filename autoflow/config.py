import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]
TOOL_TIMEOUT_SECONDS: float = float(os.getenv("TOOL_TIMEOUT_SECONDS", "30"))
TOOL_MAX_OUTPUT_BYTES: int = int(os.getenv("TOOL_MAX_OUTPUT_BYTES", "50000"))
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

llm = init_chat_model(os.environ["LLM_MODEL"], timeout=LLM_TIMEOUT_SECONDS)

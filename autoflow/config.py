import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]

llm = init_chat_model(os.environ["LLM_MODEL"])

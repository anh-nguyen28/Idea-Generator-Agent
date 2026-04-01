import os
from pathlib import Path

from dotenv import load_dotenv

# Project root (parent of src/)
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_ROUNDS = 2
COST_PER_M_INPUT = 0.075  # $ per 1M input tokens (Flash tier, approximate)
COST_PER_M_OUTPUT = 0.30  # $ per 1M output tokens
API_ENV_KEY = "GEMINI_API_KEY"

LLM_MAX_RETRIES = 3
LLM_BACKOFF_BASE_SEC = 1.5
LLM_CALL_TIMEOUT_SEC = 120

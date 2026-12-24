"""All settings, from the environment or `.env`."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("DATA_DIR") or ROOT / "data")  # downloaded: the published conversations
CACHE = Path(os.getenv("CACHE_DIR") or ROOT / ".cache")  # made here: selected histories, vectors, search models

# The published data, at one fixed commit.
SOURCE = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f"
)

LOCAL_MODEL = "qwen3.5:4b"
LLM_PROVIDER = os.getenv("LLM_PROVIDER") or "ollama"  # ollama | openai (and everything compatible) | anthropic
LLM_MODEL = os.getenv("LLM_MODEL") or {"ollama": LOCAL_MODEL, "anthropic": "claude-opus-5-6"}.get(LLM_PROVIDER, "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or ""

QDRANT_URL = os.getenv("QDRANT_URL") or ""  # empty: a folder on this computer, no server
THREADS = int(os.getenv("THREADS") or 0) or None  # None: all cores

PIECE_CHARS = 1200  # a longer message is stored in pieces of this size
CONTEXT_TOKENS = int(os.getenv("CONTEXT_TOKENS") or 2000)  # what the model gets to read, the same for every arrangement

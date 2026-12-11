"""Configuration loader for Section A (reads env vars with .env fallback)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

SECTION_A_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = SECTION_A_DIR.parent

# Load root .env then section_a/.env without overriding explicit process env vars
load_dotenv(ROOT_DIR / ".env", override=False)
load_dotenv(SECTION_A_DIR / ".env", override=False)


@dataclass(frozen=True)
class AppConfig:
    data_db: str
    docs_dir: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    max_llm_calls: int = 10
    tool_retries: int = 1
    llm_timeout_s: float = 60.0

    @classmethod
    def from_env(cls) -> "AppConfig":
        default_db = str(SECTION_A_DIR / "data" / "vridhi.db")
        default_docs = str(SECTION_A_DIR / "data" / "docs")
        return cls(
            data_db=os.environ.get("DATA_DB", default_db),
            docs_dir=os.environ.get("DOCS_DIR", default_docs),
            llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
            llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
            llm_model=os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile"),
        )

"""Runtime settings, read explicitly from the environment.

Nothing here runs at import time: call Settings.from_env() from an entrypoint
(after loading .env) and pass the result into the services that need it.
"""

import os
from dataclasses import dataclass
from typing import Optional

DEFAULT_SEC_USER_AGENT = "Nittany AI ELP educational-project contact@example.com"
DEFAULT_DB_PATH = "team1_evidence.db"
# Models are served through OpenRouter (OpenAI-compatible API).
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4-flash"
DEFAULT_WORKSPACE = "default"
# Fallback list prices in USD per million tokens for DEFAULT_MODEL, used only
# when OpenRouter does not report a call's actual cost (override via env).
DEFAULT_INPUT_PRICE_PER_M = 0.12
DEFAULT_OUTPUT_PRICE_PER_M = 0.17


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


class MissingSettingsError(RuntimeError):
    """Raised when a required API key is not configured."""


@dataclass(frozen=True)
class Settings:
    tavily_api_key: Optional[str]
    openrouter_api_key: Optional[str]
    sec_user_agent: str = DEFAULT_SEC_USER_AGENT
    db_path: str = DEFAULT_DB_PATH
    model: str = DEFAULT_MODEL
    workspace: str = DEFAULT_WORKSPACE
    private_sessions: bool = False
    llm_input_price_per_m: float = DEFAULT_INPUT_PRICE_PER_M
    llm_output_price_per_m: float = DEFAULT_OUTPUT_PRICE_PER_M

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            tavily_api_key=os.getenv("TAVILY_API_KEY"),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
            sec_user_agent=os.getenv("SEC_USER_AGENT", DEFAULT_SEC_USER_AGENT),
            db_path=os.getenv("EVIDENCE_DB", DEFAULT_DB_PATH),
            model=(os.getenv("LLM_MODEL") or "").strip() or DEFAULT_MODEL,
            workspace=(os.getenv("RESEARCH_WORKSPACE") or "").strip() or DEFAULT_WORKSPACE,
            private_sessions=_env_bool("RESEARCH_PRIVATE_SESSIONS"),
            llm_input_price_per_m=_env_float("LLM_INPUT_PRICE_PER_M", DEFAULT_INPUT_PRICE_PER_M),
            llm_output_price_per_m=_env_float("LLM_OUTPUT_PRICE_PER_M", DEFAULT_OUTPUT_PRICE_PER_M),
        )

    def require_api_keys(self) -> None:
        missing = [
            name
            for name, value in (
                ("TAVILY_API_KEY", self.tavily_api_key),
                ("OPENROUTER_API_KEY", self.openrouter_api_key),
            )
            if not value
        ]
        if missing:
            raise MissingSettingsError(
                f"Missing API key. Add {' and '.join(missing)} "
                "to a .env file beside this script."
            )

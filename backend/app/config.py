"""Centralized application settings, loaded from environment variables and .env."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Root .env when running from backend/, local .env as fallback.
        # Real environment variables always take precedence (e.g. in Docker).
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_provider: Literal["gemini", "ollama"] = "gemini"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    llm_timeout_seconds: float = 60.0
    # Price per million tokens (USD), only used to estimate the cost of a task.
    llm_input_price_per_mtok: float = 0.0
    llm_output_price_per_mtok: float = 0.0

    # Tools
    tavily_api_key: SecretStr | None = None
    # Identifying User-Agent (with contact) required by Nominatim; sent by all web tools.
    nominatim_user_agent: str = "TravelAgentAI/0.1"
    # Max characters of page text returned by fetch_page.
    fetch_page_max_chars: int = 3000
    # How long a tool result is reused for the same tool + arguments; 0 disables the cache.
    tool_cache_ttl_seconds: float = 3600

    # Agent
    agent_max_steps: int = 10
    # Token budget for one run: input + output tokens of all LLM calls, as reported.
    agent_max_tokens: int = 100_000
    tool_timeout_seconds: float = 15.0

    # Database
    database_url: str = "postgresql+asyncpg://travelagent:change-me@localhost:5432/travelagent"
    # Connection with a read-only role, used by query_database (the tool is disabled
    # when this is not set).
    database_readonly_url: str | None = None

    # API
    cors_origins: list[str] = ["http://localhost:3000"]
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()

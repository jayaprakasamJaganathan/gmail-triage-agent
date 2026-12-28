"""Typed application settings loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for LLM, Gmail, Telegram, safety, and storage."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local Ollama endpoint accessed through the OpenAI-compatible API.
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    ollama_api_key: str = Field(default="ollama")
    ollama_model: str = Field(default="qwen3.8:9b")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Safety gates: deletions are simulated and gated behind approval by default.
    dry_run: bool = Field(default=True)
    require_approval: bool = Field(default=True)
    use_mock_gmail: bool = Field(default=False)
    max_emails_per_run: int = Field(default=50, ge=1, le=500)
    gmail_query: str = Field(default="in:inbox is:unread")

    # Gmail OAuth2 credential files.
    gmail_credentials_file: Path = Field(default=Path("secrets/credentials.json"))
    gmail_token_file: Path = Field(default=Path("secrets/token.json"))

    # Telegram delivery configuration.
    telegram_bot_token: str = Field(default="")
    telegram_chat_id: str = Field(default="")

    # Local persistence paths for memory, audit logs, and knowledge rules.
    data_dir: Path = Field(default=Path("data"))
    sqlite_db_path: Path = Field(default=Path("data/agent_memory.db"))
    rules_file: Path = Field(default=Path("data/rules.json"))

    @property
    def telegram_enabled(self) -> bool:
        """Return True when both Telegram bot token and chat ID are configured."""
        return bool(self.telegram_bot_token.strip() and self.telegram_chat_id.strip())

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.rules_file.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton instance of application settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings

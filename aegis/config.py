"""Configuration settings for Aegis using pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Aegis application settings loaded from environment variables (prefix AEGIS_)."""

    model_config = SettingsConfigDict(
        env_prefix="AEGIS_",
        env_file=".env",
        extra="ignore",
        # docker compose passes `${VAR:-}` as an empty string when unset; treat that as unset.
        env_ignore_empty=True,
    )

    provider: Optional[Literal["anthropic", "openai", "gemini"]] = Field(
        default=None,
        description="LLM provider: 'anthropic', 'openai' or 'gemini'. Required for running analyses.",
    )
    model: Optional[str] = Field(
        default=None,
        description="Default LLM model name. Required when provider is configured.",
    )
    judge_model: Optional[str] = Field(
        default=None,
        description="Judge LLM model name for verification (defaults to `model`).",
    )
    task_timeout_s: int = Field(
        default=600,
        ge=10,
        description="Wall-clock limit for one analysis run, in seconds.",
    )
    max_concurrent_tasks: int = Field(
        default=2,
        ge=1,
        description="How many analysis runs may execute at the same time.",
    )
    sql_timeout_s: float = Field(
        default=10.0,
        gt=0,
        description="Execution timeout for one SQL query, in seconds.",
    )
    agent_step_limit: int = Field(
        default=8,
        ge=1,
        description="Maximum tool-calling steps per specialist agent.",
    )
    tool_output_limit: int = Field(
        default=8000,
        ge=500,
        description="Maximum characters of one tool result sent back to the model.",
    )
    dataset_max_bytes: int = Field(
        default=20 * 1024 * 1024,
        description="Maximum dataset upload size in bytes (20 MB).",
    )
    dataset_max_rows: int = Field(
        default=200_000,
        description="Maximum number of rows in dataset.",
    )
    dataset_max_cols: int = Field(
        default=100,
        description="Maximum number of columns in dataset.",
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="SentenceTransformer model used for document search.",
    )
    corpus_dir: Path = Field(
        default=REPO_ROOT / "corpus",
        description="Folder of Markdown reference documents loaded into document search at startup.",
    )
    sample_dataset: Path = Field(
        default=REPO_ROOT / "data" / "samples" / "fleet_snapshot.csv",
        description="Dataset used when a run does not upload its own CSV.",
    )
    eval_results: Path = Field(
        default=REPO_ROOT / "data" / "eval" / "results.json",
        description="Evaluation summary written by scripts/evaluate.py and shown on the Results page.",
    )
    runs_dir: Path = Field(
        default=REPO_ROOT / "runs",
        description="Folder where finished runs are saved as JSON.",
    )
    llm_max_output_tokens: int = Field(
        default=4096,
        description="Default maximum output tokens for LLM generation.",
    )
    llm_requests_per_minute: Optional[int] = Field(
        default=None,
        ge=1,
        description="Space model requests to stay under a per-minute quota (Gemini free tier: 15). Unset: no pacing.",
    )
    llm_max_retries: int = Field(
        default=3,
        description="Maximum SDK retries for transient errors.",
    )
    llm_timeout_s: float = Field(
        default=60.0,
        description="Timeout in seconds for LLM SDK requests.",
    )
    pricing_file: str = Field(
        default=str(Path(__file__).resolve().parent / "config" / "pricing.yaml"),
        description="Path to YAML file mapping models to per-million token pricing.",
    )
    structured_mode: Literal["native", "tool"] = Field(
        default="native",
        description="Structured output strategy: 'native' (SDK parse) or 'tool' (forced tool call).",
    )

    @model_validator(mode="after")
    def validate_provider_and_model(self) -> Settings:
        """Enforce that model is explicitly configured whenever provider is set."""
        if self.provider is not None and not self.model:
            raise ValueError("model is required when provider is configured")
        return self


_global_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Retrieve the cached global settings instance."""
    global _global_settings
    if _global_settings is None:
        _global_settings = Settings()
    return _global_settings


def reset_settings(new_settings: Optional[Settings] = None) -> None:
    """Reset or override global settings (useful for tests)."""
    global _global_settings
    _global_settings = new_settings

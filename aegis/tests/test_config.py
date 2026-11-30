"""Unit tests for aegis/config.py, provider selection and the API's 503 when no LLM is set up."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from aegis.api.main import app
from aegis.config import Settings, reset_settings
from aegis.llm import (
    AnthropicProvider,
    LLMNotConfiguredError,
    OpenAIProvider,
    get_llm_provider,
)


def test_settings_defaults(monkeypatch):
    for name in ("AEGIS_PROVIDER", "AEGIS_MODEL"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert s.provider is None
    assert s.model is None
    assert s.agent_step_limit == 8
    assert s.tool_output_limit == 8000
    assert s.sql_timeout_s == 10.0
    assert s.max_concurrent_tasks == 2
    assert s.dataset_max_bytes == 20 * 1024 * 1024
    assert s.dataset_max_rows == 200_000
    assert s.dataset_max_cols == 100
    assert s.embedding_model == "all-MiniLM-L6-v2"


def test_settings_provider_and_model_validation():
    s_anthropic = Settings(provider="anthropic", model="claude-sonnet-5-5")
    assert s_anthropic.provider == "anthropic"
    assert s_anthropic.model == "claude-sonnet-5-5"

    s_openai = Settings(provider="openai", model="gpt-4o")
    assert s_openai.provider == "openai"

    with pytest.raises(ValidationError, match="model is required"):
        Settings(provider="anthropic", model=None)

    with pytest.raises(ValidationError):
        Settings(provider="invalid_provider", model="some-model")


def test_provider_classes_require_model_without_defaults():
    with pytest.raises(TypeError):
        OpenAIProvider()  # type: ignore

    with pytest.raises(TypeError):
        AnthropicProvider()  # type: ignore


def test_get_llm_provider_from_settings(monkeypatch):
    with pytest.raises(LLMNotConfiguredError, match="No LLM provider configured"):
        get_llm_provider(settings=Settings(provider=None))

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anth-key")
    provider_anth = get_llm_provider(settings=Settings(provider="anthropic", model="claude-custom"))
    assert isinstance(provider_anth, AnthropicProvider)
    assert provider_anth.model == "claude-custom"

    monkeypatch.setenv("OPENAI_API_KEY", "test-oai-key")
    provider_oai = get_llm_provider(settings=Settings(provider="openai", model="gpt-4o-custom"))
    assert isinstance(provider_oai, OpenAIProvider)


def test_create_run_returns_503_when_no_provider():
    reset_settings(Settings(provider=None))
    with TestClient(app) as client:
        resp = client.post("/api/runs", json={"query": "Which engine first?"})
    assert resp.status_code == 503
    assert "No LLM provider configured" in resp.json()["detail"]


def test_create_run_returns_503_when_api_key_missing(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    reset_settings(Settings(provider="anthropic", model="claude-sonnet-5-5"))
    with TestClient(app) as client:
        resp = client.post("/api/runs", json={"query": "Which engine first?"})
        assert resp.status_code == 503
        assert "ANTHROPIC_API_KEY" in resp.json()["detail"]

        health = client.get("/api/health").json()
        assert health["llm_ready"] is False
        assert "ANTHROPIC_API_KEY" in health["llm_problem"]

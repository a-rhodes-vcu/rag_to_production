import pytest
import os
from rag_pipeline.config import PipelineConfig


def test_config_loads_from_env(monkeypatch):
    """Config correctly reads values from environment variables."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-123")
    monkeypatch.setenv("CSV_PATH", "products.csv")
    monkeypatch.setenv("TOP_K", "5")

    config = PipelineConfig()

    assert config.anthropic_api_key == "test-key-123"
    assert config.csv_path == "products.csv"
    assert config.top_k == 5


def test_config_validate_passes_with_valid_config(monkeypatch):
    """validate() does not raise when config is complete."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-123")
    monkeypatch.setenv("CSV_PATH", "products.csv")

    config = PipelineConfig()
    config.validate()  # should not raise


def test_config_validate_fails_without_api_key(monkeypatch):
    """validate() raises if ANTHROPIC_API_KEY is missing."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    config = PipelineConfig()

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        config.validate()


def test_config_top_k_default(monkeypatch):
    """TOP_K defaults to a sensible value if not set."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-123")
    monkeypatch.setenv("CSV_PATH", "products.csv")
    monkeypatch.delenv("TOP_K", raising=False)

    config = PipelineConfig()

    assert config.top_k == 5


def test_config_csv_path_uses_default_when_not_set(monkeypatch):
    """CSV_PATH falls back to default when not set."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-123")
    monkeypatch.delenv("CSV_PATH", raising=False)

    config = PipelineConfig()

    assert config.csv_path == "data/documents.csv"
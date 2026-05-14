import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)


def _load_yaml() -> dict:
    """Load config.yaml from the project root."""
    path = _PROJECT_ROOT / "config.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


# Actually call the function and assign the result
_cfg = _load_yaml()


@dataclass
class PipelineConfig:
    # From .env — secrets
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    csv_path: str = field(
        default_factory=lambda: os.getenv("CSV_PATH", "data/documents.csv")
    )

    # From config.yaml — application settings
    top_k: int = field(
        default_factory=lambda: _cfg.get("retriever", {}).get("top_k", 5)
    )
    temperature: float = field(
        default_factory=lambda: _cfg.get("pipeline", {}).get("temperature", 0.7)
    )
    max_tokens: int = field(
        default_factory=lambda: _cfg.get("pipeline", {}).get("max_tokens", 1000)
    )
    log_level: str = field(
        default_factory=lambda: _cfg.get("logging", {}).get("level", "INFO")
    )

    def validate(self) -> None:
        if not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set (e.g. in .env or the container environment).")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
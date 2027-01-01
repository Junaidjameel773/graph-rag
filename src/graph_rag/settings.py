"""Settings read from `GRAPHRAG_*` environment variables."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = field(default="", repr=False)
    llm_model: str = "qwen2.5:7b"
    embedding_model: str = "nomic-embed-text"
    db_path: str = "./data/graph.db"
    mode: str = "hybrid"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        """Unset and blank variables fall back to the defaults."""
        values = {f.name: env.get(f"GRAPHRAG_{f.name.upper()}", "").strip() for f in fields(cls)}
        return cls(**{name: value for name, value in values.items() if value})

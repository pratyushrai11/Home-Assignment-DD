"""Settings, read from the environment (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Minimal .env loader (no extra dependency). Real environment variables win."""
    p = ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _env(name: str, default: str = "") -> str:
    """Environment value; an empty value (e.g. `LLM_TIMEOUT_S=` copied from .env.example) counts as unset."""
    v = os.environ.get(name, "").strip()
    return v if v else default


@dataclass
class Config:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_tool_mode: str = "auto"        # auto | native | json
    llm_timeout_s: float = 120.0
    llm_temperature: float = 0.0
    llm_reasoning_effort: str = ""     # optional, e.g. "minimal"/"low" for thinking models (Gemini 3, o-series)
    max_llm_calls: int = 10            # hard cap per case (assignment rule)
    tool_retries: int = 2              # retries after the first attempt
    tool_timeout_s: float = 30.0
    data_db: str = ""
    docs_dir: str = ""
    tool_faults: dict = field(default_factory=dict)  # test-only fault injection

    @classmethod
    def from_env(cls) -> "Config":
        _load_dotenv()
        faults = {}
        for part in filter(None, _env("TOOL_FAULTS").split(",")):
            name, _, n = part.partition(":")
            faults[name.strip()] = int(n or 1)
        return cls(
            llm_base_url=_env("LLM_BASE_URL", "http://localhost:11434/v1"),
            llm_api_key=_env("LLM_API_KEY", "not-needed"),
            llm_model=_env("LLM_MODEL"),
            llm_tool_mode=_env("LLM_TOOL_MODE", "auto").lower(),
            llm_timeout_s=float(_env("LLM_TIMEOUT_S", "120")),
            llm_reasoning_effort=_env("LLM_REASONING_EFFORT"),
            max_llm_calls=min(10, int(_env("MAX_LLM_CALLS", "10"))),
            tool_retries=int(_env("TOOL_RETRIES", "2")),
            tool_timeout_s=float(_env("TOOL_TIMEOUT_S", "30")),
            data_db=str(Path(_env("DATA_DB") or ROOT / "data" / "erp.db").resolve()),
            docs_dir=str(Path(_env("DOCS_DIR") or ROOT / "data" / "docs").resolve()),
            tool_faults=faults,
        )
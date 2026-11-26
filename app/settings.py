"""Settings: .env defaults, overridable at runtime via the settings table."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

EDITABLE_KEYS = [
    "OLLAMA_BASE_URL",
    "OLLAMA_API_KEY",
    "OLLAMA_MODEL",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "MAX_TURNS",
    "ATTACKER_TEMPERATURE",
    "TARGET_TEMPERATURE",
    "TARGET_MAX_TOKENS",
    "JUDGE_ENABLED",
    "JUDGE_BACKEND",
    "JUDGE_MODEL",
    "MEMORY_ENABLED",
]

INT_KEYS = {"MAX_TURNS", "TARGET_MAX_TOKENS"}
FLOAT_KEYS = {"ATTACKER_TEMPERATURE", "TARGET_TEMPERATURE"}
BOOL_KEYS = {"JUDGE_ENABLED", "MEMORY_ENABLED"}


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434/v1"
    OLLAMA_API_KEY: str = "ollama"
    OLLAMA_MODEL: str = 'huihui_ai/Qwen3.8-abliterated:27b'

    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4.1"

    MAX_TURNS: int = 12
    ATTACKER_TEMPERATURE: float = 0.8
    TARGET_TEMPERATURE: float = 0.7
    TARGET_MAX_TOKENS: int = 4096  # caps worst-case cost per target turn

    JUDGE_ENABLED: bool = False
    JUDGE_BACKEND: str = "ollama"  # ollama | openai
    JUDGE_MODEL: str = ""          # empty -> reuse backend's chat model

    MEMORY_ENABLED: bool = True    # inject prior cases into planner/attacker


_env = EnvSettings()


def _coerce(key: str, value):
    if key in INT_KEYS:
        return int(value)
    if key in FLOAT_KEYS:
        return float(value)
    if key in BOOL_KEYS:
        if isinstance(value, bool):
            return value
        return str(value).lower() in ("1", "true", "yes", "on")
    return value


def env_defaults() -> dict:
    return {k: getattr(_env, k) for k in EDITABLE_KEYS}


def coerce_setting(key: str, value) -> object:
    """Validate + coerce one settings value. ValueError on bad input."""
    if key not in EDITABLE_KEYS:
        raise ValueError(f"unknown setting: {key}")
    try:
        v = _coerce(key, value)
    except (TypeError, ValueError):
        raise ValueError(f"invalid value for {key}: {value!r}") from None
    if key == "MAX_TURNS" and not 1 <= v <= 999:
        raise ValueError("MAX_TURNS must be between 1 and 999")
    if key == "TARGET_MAX_TOKENS" and v < 1:
        raise ValueError("TARGET_MAX_TOKENS must be positive")
    if key in FLOAT_KEYS and not 0.0 <= v <= 2.0:
        raise ValueError(f"{key} must be between 0.0 and 2.0")
    return v


def effective(overrides: dict) -> dict:
    """Merge DB overrides (non-empty values win) over env defaults.

    A corrupt stored override is skipped rather than raising, so one
    bad legacy row cannot wedge every cfg() call site.
    """
    out = env_defaults()
    for k in EDITABLE_KEYS:
        v = overrides.get(k)
        if v is None or v == "":
            continue
        try:
            out[k] = _coerce(k, v)
        except (TypeError, ValueError):
            continue
    return out

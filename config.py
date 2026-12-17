import math
import os
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values, find_dotenv, load_dotenv

_DOTENV_PATH = find_dotenv()
_ENVIRONMENT_PROVIDER = os.environ.get("AI_PROVIDER")
_DOTENV_PROVIDER = (
    dotenv_values(_DOTENV_PATH).get("AI_PROVIDER") if _DOTENV_PATH else None
)
load_dotenv(_DOTENV_PATH or None)

ProviderName = Literal["openai", "gemini"]
ProviderConfigSource = Literal["environment", ".env", "default"]


def get_provider_config_source() -> ProviderConfigSource:
    environment_provider = os.getenv("AI_PROVIDER")
    if _ENVIRONMENT_PROVIDER is not None or (
        environment_provider is not None
        and (
            _DOTENV_PROVIDER is None
            or environment_provider.strip().lower()
            != _DOTENV_PROVIDER.strip().lower()
        )
    ):
        return "environment"
    if _DOTENV_PROVIDER is not None:
        return ".env"
    return "default"


@dataclass(frozen=True)
class Settings:
    provider: ProviderName
    api_key: str | None = field(repr=False)
    model: str
    ai_timeout: float
    ai_max_retries: int
    ai_temperature: float
    agent_max_iterations: int
    openai_base_url: str | None = field(default=None, repr=False)


def get_settings(*, require_api_key: bool = True) -> Settings:
    provider_value = os.getenv("AI_PROVIDER", "openai").strip().lower()
    if provider_value == "openai":
        provider: ProviderName = "openai"
    elif provider_value == "gemini":
        provider = "gemini"
    else:
        raise ValueError("AI_PROVIDER must be either 'openai' or 'gemini'.")

    key_variable = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
    model_variable = "OPENAI_MODEL" if provider == "openai" else "GEMINI_MODEL"
    default_model = "gpt-4.1-mini" if provider == "openai" else "gemini-3.5-flash-lite"

    raw_key = os.getenv(key_variable, "").strip()
    api_key = raw_key or None
    if api_key and api_key.upper().startswith("YOUR_"):
        api_key = None
    if require_api_key and not api_key:
        raise ValueError(
            f"{key_variable} is required when AI_PROVIDER={provider}."
        )

    model_value = os.getenv(model_variable)
    model = default_model if model_value is None else model_value.strip()
    if not model or model.upper().startswith("YOUR_"):
        raise ValueError(
            f"{model_variable} must be set to a model name for {provider}."
        )

    try:
        timeout = float(os.getenv("AI_TIMEOUT", "60"))
        max_retries = int(os.getenv("AI_MAX_RETRIES", "3"))
        temperature = float(os.getenv("AI_TEMPERATURE", "0.2"))
        max_iterations = int(os.getenv("AGENT_MAX_ITERATIONS", "8"))
    except ValueError as exc:
        raise ValueError(
            "AI_TIMEOUT, AI_MAX_RETRIES, AI_TEMPERATURE, and "
            "AGENT_MAX_ITERATIONS must be numeric."
        ) from exc

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("AI_TIMEOUT must be greater than zero.")
    if max_retries < 0:
        raise ValueError("AI_MAX_RETRIES cannot be negative.")
    if not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("AI_TEMPERATURE must be between 0 and 2.")
    if not 1 <= max_iterations <= 100:
        raise ValueError("AGENT_MAX_ITERATIONS must be between 1 and 100.")

    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    if provider == "openai" and base_url:
        parsed_url = urlsplit(base_url)
        if (
            parsed_url.scheme not in ("http", "https")
            or not parsed_url.netloc
            or parsed_url.username
            or parsed_url.password
        ):
            raise ValueError("OPENAI_BASE_URL must be an absolute HTTP or HTTPS URL.")

    return Settings(
        provider=provider,
        api_key=api_key,
        model=model,
        ai_timeout=timeout,
        ai_max_retries=max_retries,
        ai_temperature=temperature,
        agent_max_iterations=max_iterations,
        openai_base_url=base_url if provider == "openai" else None,
    )

import importlib.util

from config import Settings, get_settings
from providers.base_provider import Provider, ProviderUnavailableError


def create_provider(settings: Settings | None = None) -> Provider:
    settings = settings or get_settings()
    if settings.provider == "openai":
        try:
            from providers.openai_provider import OpenAIProvider
        except ModuleNotFoundError as exc:
            raise ProviderUnavailableError(
                "OpenAI SDK is unavailable. Install the project requirements."
            ) from exc
        return OpenAIProvider(settings)
    if settings.provider == "gemini":
        try:
            from providers.gemini_provider import GeminiProvider
        except ModuleNotFoundError as exc:
            raise ProviderUnavailableError(
                "Gemini SDK is unavailable. Install the project requirements."
            ) from exc
        return GeminiProvider(settings)
    raise ValueError("AI_PROVIDER must be either 'openai' or 'gemini'.")


def provider_sdk_available(provider: str) -> bool:
    module_name = {"openai": "openai", "gemini": "google.genai"}.get(provider)
    if module_name is None:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False

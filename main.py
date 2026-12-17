import argparse
import logging

from agent import run_agent
from config import Settings, get_provider_config_source, get_settings
from providers.base_provider import ProviderError
from providers.provider_factory import provider_sdk_available


def _log_provider_configuration(settings: Settings) -> None:
    logger = logging.getLogger(__name__)
    logger.info("Provider: %s", settings.provider)
    logger.info("Model: %s", settings.model)
    logger.info("Configuration source (AI_PROVIDER): %s", get_provider_config_source())
    logger.info("API key configured: %s", "yes" if settings.api_key else "no")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local research assistant using OpenAI or Gemini."
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show selected provider configuration without making an API request.",
    )
    parser.add_argument(
        "goal",
        nargs="?",
        help="Research task to complete. If omitted, you will be prompted.",
    )
    args = parser.parse_args()
    if args.status:
        try:
            settings = get_settings(require_api_key=False)
        except ValueError as exc:
            logging.getLogger(__name__).error("%s", exc)
            return 2
        print(f"Provider: {settings.provider}")
        print(f"Model: {settings.model}")
        print(f"Configuration source (AI_PROVIDER): {get_provider_config_source()}")
        print(f"API key configured: {'yes' if settings.api_key else 'no'}")
        print(
            "Provider SDK available: "
            f"{'yes' if provider_sdk_available(settings.provider) else 'no'}"
        )
        return 0

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        settings = get_settings(require_api_key=False)
        _log_provider_configuration(settings)
        if not settings.api_key:
            key_variable = (
                "OPENAI_API_KEY" if settings.provider == "openai" else "GEMINI_API_KEY"
            )
            raise ValueError(
                f"{key_variable} is required when AI_PROVIDER={settings.provider}."
            )
        goal = args.goal or input("What would you like to research? ").strip()
        result = run_agent(goal, settings=settings)
    except (ProviderError, ValueError) as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1

    print(result.answer)
    if result.status != "completed":
        logging.getLogger(__name__).error("Agent stopped with status: %s", result.status)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

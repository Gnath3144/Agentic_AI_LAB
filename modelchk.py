
from openai import OpenAIError

from config import get_settings
from providers.openai_provider import get_openai_client


def main() -> int:
    settings = get_settings()
    if settings.provider != "openai":
        raise SystemExit("modelchk.py requires AI_PROVIDER=openai.")

    try:
        models = get_openai_client(settings).models.list()
    except OpenAIError:
        raise SystemExit(
            "Could not list OpenAI models. Check the key, endpoint, and account access."
        ) from None

    for model in models.data:
        print(model.id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
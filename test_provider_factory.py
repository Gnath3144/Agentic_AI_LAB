import unittest
from unittest.mock import patch

from config import ProviderName, Settings
from providers import provider_factory
from providers.provider_factory import create_provider, provider_sdk_available


def settings_for(provider: ProviderName) -> Settings:
    return Settings(
        provider=provider,
        api_key=f"{provider}-test-key",
        model=f"{provider}-test-model",
        ai_timeout=30,
        ai_max_retries=2,
        ai_temperature=0.2,
        agent_max_iterations=8,
    )


class ProviderFactoryTests(unittest.TestCase):
    @patch("providers.openai_provider.OpenAIProvider")
    def test_creates_openai_adapter(self, adapter_mock) -> None:
        settings = settings_for("openai")

        provider = create_provider(settings)

        adapter_mock.assert_called_once_with(settings)
        self.assertIs(provider, adapter_mock.return_value)

    @patch("providers.gemini_provider.GeminiProvider")
    def test_creates_gemini_adapter(self, adapter_mock) -> None:
        settings = settings_for("gemini")

        provider = create_provider(settings)

        adapter_mock.assert_called_once_with(settings)
        self.assertIs(provider, adapter_mock.return_value)

    def test_both_sdk_packages_are_available(self) -> None:
        self.assertTrue(provider_sdk_available("openai"))
        self.assertTrue(provider_sdk_available("gemini"))
        self.assertFalse(provider_sdk_available("unsupported"))

    @patch("providers.provider_factory.get_settings")
    def test_invalid_provider_configuration_is_rejected(self, get_settings_mock) -> None:
        get_settings_mock.side_effect = ValueError("Invalid AI_PROVIDER.")

        with self.assertRaisesRegex(ValueError, "AI_PROVIDER"):
            provider_factory.create_provider()


if __name__ == "__main__":
    unittest.main()

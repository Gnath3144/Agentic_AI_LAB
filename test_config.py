import os
import unittest
from unittest.mock import patch

from config import Settings, get_provider_config_source, get_settings
from providers.openai_provider import clear_openai_client_cache, get_openai_client


class ConfigurationTests(unittest.TestCase):
    def test_provider_source_reports_environment_override(self) -> None:
        with patch.dict(
            os.environ,
            {"AI_PROVIDER": "different-from-dotenv"},
            clear=True,
        ):
            self.assertEqual(get_provider_config_source(), "environment")

    def test_openai_selected_with_only_openai_key(self) -> None:
        with patch.dict(
            os.environ,
            {"AI_PROVIDER": " OpenAI ", "OPENAI_API_KEY": "test-openai-key"},
            clear=True,
        ):
            settings = get_settings()

        self.assertEqual(settings.provider, "openai")
        self.assertEqual(settings.model, "gpt-4.1-mini")
        self.assertEqual(settings.api_key, "test-openai-key")

    def test_gemini_selected_with_only_gemini_key(self) -> None:
        with patch.dict(
            os.environ,
            {"AI_PROVIDER": " GEMINI ", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            settings = get_settings()

        self.assertEqual(settings.provider, "gemini")
        self.assertEqual(settings.model, "gemini-3.5-flash-lite")
        self.assertEqual(settings.api_key, "test-gemini-key")
        self.assertIsNone(settings.openai_base_url)

    def test_invalid_provider_is_rejected(self) -> None:
        with patch.dict(os.environ, {"AI_PROVIDER": "other"}, clear=True):
            with self.assertRaisesRegex(ValueError, "AI_PROVIDER"):
                get_settings(require_api_key=False)

    def test_missing_selected_provider_key_is_rejected(self) -> None:
        with patch.dict(os.environ, {"AI_PROVIDER": "gemini"}, clear=True):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                get_settings()

    def test_missing_unused_provider_key_is_accepted(self) -> None:
        with patch.dict(
            os.environ,
            {"AI_PROVIDER": "openai", "OPENAI_API_KEY": "test-openai-key"},
            clear=True,
        ):
            settings = get_settings()

        self.assertEqual(settings.provider, "openai")

    def test_invalid_selected_model_is_rejected(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AI_PROVIDER": "gemini",
                "GEMINI_API_KEY": "test-gemini-key",
                "GEMINI_MODEL": " ",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "GEMINI_MODEL"):
                get_settings()

    def test_invalid_numeric_configuration_is_rejected(self) -> None:
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-key", "AI_TIMEOUT": "inf"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "AI_TIMEOUT"):
                get_settings()

    def test_settings_repr_does_not_expose_credentials_or_base_url(self) -> None:
        settings = Settings(
            provider="openai",
            api_key="private-test-key",
            model="gpt-test",
            ai_timeout=30,
            ai_max_retries=2,
            ai_temperature=0.2,
            agent_max_iterations=8,
            openai_base_url="https://private.example/v1",
        )
        self.assertNotIn("private-test-key", repr(settings))
        self.assertNotIn("private.example", repr(settings))


class OpenAIClientTests(unittest.TestCase):
    def tearDown(self) -> None:
        clear_openai_client_cache()

    @patch("providers.openai_provider.OpenAI")
    def test_initializes_one_reusable_client_with_optional_base_url(
        self, openai_mock
    ) -> None:
        settings = Settings(
            provider="openai",
            api_key="test-key",
            model="gpt-test",
            ai_timeout=30,
            ai_max_retries=2,
            ai_temperature=0.2,
            agent_max_iterations=8,
            openai_base_url="https://api.example/v1",
        )

        first_client = get_openai_client(settings)
        second_client = get_openai_client(settings)

        self.assertIs(first_client, second_client)
        openai_mock.assert_called_once_with(
            api_key="test-key",
            timeout=30,
            max_retries=2,
            base_url="https://api.example/v1",
        )


if __name__ == "__main__":
    unittest.main()

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from agent import AgentResult
from config import Settings
from main import main


class MainStatusTests(unittest.TestCase):
    @patch("main.provider_sdk_available", return_value=True)
    @patch(
        "main.get_settings",
        return_value=Settings(
            provider="gemini",
            api_key=None,
            model="gemini-test",
            ai_timeout=30,
            ai_max_retries=2,
            ai_temperature=0.2,
            agent_max_iterations=8,
        ),
    )
    def test_status_is_safe_when_selected_key_is_missing(
        self, get_settings_mock, sdk_available_mock
    ) -> None:
        output = io.StringIO()
        with patch.object(sys, "argv", ["main.py", "--status"]), redirect_stdout(output):
            exit_code = main()

        self.assertEqual(exit_code, 0)
        self.assertIn("Provider: gemini", output.getvalue())
        self.assertIn("API key configured: no", output.getvalue())
        self.assertIn("Configuration source (AI_PROVIDER):", output.getvalue())
        self.assertIn("Provider SDK available: yes", output.getvalue())
        self.assertNotIn("api_key", output.getvalue().lower())
        get_settings_mock.assert_called_once_with(require_api_key=False)
        sdk_available_mock.assert_called_once_with("gemini")

    @patch("main.run_agent")
    @patch("main.get_provider_config_source", return_value=".env")
    @patch("main.get_settings")
    def test_startup_logs_safe_provider_configuration(
        self, get_settings_mock, source_mock, run_agent_mock
    ) -> None:
        settings = Settings(
            provider="gemini",
            api_key="private-test-key",
            model="gemini-test",
            ai_timeout=30,
            ai_max_retries=2,
            ai_temperature=0.2,
            agent_max_iterations=8,
        )
        get_settings_mock.return_value = settings
        run_agent_mock.return_value = AgentResult(
            answer="Done.",
            status="completed",
            iterations=1,
            tool_calls=0,
            provider="gemini",
        )

        with patch.object(sys, "argv", ["main.py", "test task"]):
            with self.assertLogs("main", level="INFO") as logs:
                exit_code = main()

        self.assertEqual(exit_code, 0)
        diagnostic = "\n".join(logs.output)
        self.assertIn("Provider: gemini", diagnostic)
        self.assertIn("Model: gemini-test", diagnostic)
        self.assertIn("Configuration source (AI_PROVIDER): .env", diagnostic)
        self.assertIn("API key configured: yes", diagnostic)
        self.assertNotIn(settings.api_key, diagnostic)
        get_settings_mock.assert_called_once_with(require_api_key=False)
        source_mock.assert_called_once_with()
        run_agent_mock.assert_called_once_with("test task", settings=settings)


if __name__ == "__main__":
    unittest.main()

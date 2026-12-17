import os
import unittest
from unittest.mock import patch

from agent import run_agent
from config import ProviderName, get_settings

LIVE_TESTS_ENABLED = os.getenv("RUN_LIVE_PROVIDER_TESTS") == "1"


@unittest.skipUnless(
    LIVE_TESTS_ENABLED,
    "Set RUN_LIVE_PROVIDER_TESTS=1 to enable live API tests.",
)
class LiveProviderTests(unittest.TestCase):
    def _run_live_tool_call(self, provider: ProviderName) -> None:
        with patch.dict(os.environ, {"AI_PROVIDER": provider}):
            settings = get_settings(require_api_key=False)
        if not settings.api_key:
            self.skipTest(f"No API key configured for {provider}.")

        result = run_agent(
            "Use the calculate tool for 2 + 2 and state the result.",
            settings=settings,
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.provider, provider)
        self.assertEqual(result.tool_calls, 1)
        self.assertIn("4", result.answer)

    def test_openai_live_function_call(self) -> None:
        self._run_live_tool_call("openai")

    def test_gemini_live_function_call(self) -> None:
        self._run_live_tool_call("gemini")


if __name__ == "__main__":
    unittest.main()

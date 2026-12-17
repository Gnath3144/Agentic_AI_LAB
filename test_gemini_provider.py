import unittest
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors

from config import Settings
from providers.base_provider import ProviderAuthenticationError, ProviderResponseError
from providers.gemini_provider import GeminiProvider, get_gemini_client
from tools.registry import TOOL_REGISTRY


class FakeInteractions:
    def __init__(self, results) -> None:
        self.results = iter(results)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


class GeminiProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            provider="gemini",
            api_key="test-key",
            model="gemini-test",
            ai_timeout=45,
            ai_max_retries=3,
            ai_temperature=0.3,
            agent_max_iterations=8,
        )

    def test_normalizes_and_continues_interactions_function_call(self) -> None:
        call = SimpleNamespace(
            type="function_call",
            id="gemini-call-id",
            name="calculate",
            arguments={"expression": "2 + 2"},
        )
        research_call = SimpleNamespace(
            type="function_call",
            id="gemini-research-call-id",
            name="search_research",
            arguments={"query": "education"},
        )
        interactions = FakeInteractions(
            [
                SimpleNamespace(
                    id="interaction-1",
                    status="completed",
                    steps=[call, research_call],
                    output_text="",
                ),
                SimpleNamespace(
                    id="interaction-2",
                    status="completed",
                    steps=[],
                    output_text="4",
                ),
            ]
        )
        provider = GeminiProvider(
            self.settings,
            client=SimpleNamespace(interactions=interactions),
        )

        turn = provider.generate(
            "Calculate 2 + 2.",
            tools=[TOOL_REGISTRY["calculate"]],
            instructions="Use tools.",
        )
        final_turn = provider.continue_with_tools(
            turn,
            [
                SimpleNamespace(
                    call_id="gemini-call-id",
                    name="calculate",
                    result={"result": 4},
                ),
                SimpleNamespace(
                    call_id="gemini-research-call-id",
                    name="search_research",
                    result={"total_results": 1},
                ),
            ],
            tools=[TOOL_REGISTRY["calculate"]],
            instructions="Use tools.",
        )

        self.assertEqual(turn.tool_calls[0].call_id, "gemini-call-id")
        self.assertEqual(turn.tool_calls[0].arguments, {"expression": "2 + 2"})
        self.assertEqual(final_turn.text, "4")
        continuation = interactions.requests[1]
        self.assertEqual(continuation["previous_interaction_id"], "interaction-1")
        self.assertEqual(continuation["input"][0]["type"], "function_result")
        self.assertEqual(continuation["input"][0]["call_id"], "gemini-call-id")
        self.assertEqual(
            continuation["input"][1]["call_id"],
            "gemini-research-call-id",
        )
        self.assertNotIn(
            "additionalProperties",
            interactions.requests[0]["tools"][0]["parameters"],
        )

    def test_maps_gemini_authentication_errors(self) -> None:
        interactions = FakeInteractions(
            [errors.ClientError(401, {"message": "private diagnostic"})]
        )
        provider = GeminiProvider(
            self.settings,
            client=SimpleNamespace(interactions=interactions),
        )

        with self.assertRaises(ProviderAuthenticationError) as error:
            provider.generate("Hello.", tools=[], instructions="Answer.")

        self.assertNotIn("private diagnostic", str(error.exception))

    def test_rejects_failed_interaction(self) -> None:
        interactions = FakeInteractions(
            [SimpleNamespace(id="interaction-1", status="failed", steps=[], output_text="")]
        )
        provider = GeminiProvider(
            self.settings,
            client=SimpleNamespace(interactions=interactions),
        )

        with self.assertRaises(ProviderResponseError):
            provider.generate("Hello.", tools=[], instructions="Answer.")

    @patch("providers.gemini_provider.genai.Client")
    def test_configures_verified_timeout_and_retry_options(self, client_mock) -> None:
        get_gemini_client(self.settings)

        options = client_mock.call_args.kwargs["http_options"]
        self.assertEqual(options.timeout, 45_000)
        self.assertEqual(options.retry_options.attempts, 4)


if __name__ == "__main__":
    unittest.main()

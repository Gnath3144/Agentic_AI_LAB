import unittest
from types import SimpleNamespace

from openai import OpenAIError

from config import Settings
from providers.base_provider import ProviderError, ProviderResponseError
from providers.openai_provider import OpenAIProvider
from tools.registry import TOOL_REGISTRY


def response(response_id: str, output, output_text: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=output,
        output_text=output_text,
    )


class FakeResponses:
    def __init__(self, results) -> None:
        self.results = iter(results)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


class OpenAIProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            provider="openai",
            api_key="test-key",
            model="gpt-test",
            ai_timeout=30,
            ai_max_retries=2,
            ai_temperature=0.3,
            agent_max_iterations=8,
        )

    def test_normalizes_and_continues_responses_tool_call(self) -> None:
        call = SimpleNamespace(
            type="function_call",
            call_id="openai-call-id",
            name="calculate",
            arguments='{"expression":"2 + 2"}',
        )
        research_call = SimpleNamespace(
            type="function_call",
            call_id="openai-research-call-id",
            name="search_research",
            arguments='{"query":"education"}',
        )
        fake_responses = FakeResponses(
            [
                response("response-1", [call, research_call]),
                response("response-2", [], "4"),
            ]
        )
        provider = OpenAIProvider(
            self.settings,
            client=SimpleNamespace(responses=fake_responses),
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
                    call_id="openai-call-id",
                    name="calculate",
                    result={"result": 4},
                ),
                SimpleNamespace(
                    call_id="openai-research-call-id",
                    name="search_research",
                    result={"total_results": 1},
                ),
            ],
            tools=[TOOL_REGISTRY["calculate"]],
            instructions="Use tools.",
        )

        self.assertEqual(turn.tool_calls[0].call_id, "openai-call-id")
        self.assertEqual(turn.tool_calls[0].arguments, '{"expression":"2 + 2"}')
        self.assertEqual(final_turn.text, "4")
        self.assertEqual(fake_responses.requests[1]["previous_response_id"], "response-1")
        output = fake_responses.requests[1]["input"][0]
        self.assertEqual(output["type"], "function_call_output")
        self.assertEqual(output["call_id"], "openai-call-id")
        self.assertEqual(
            fake_responses.requests[1]["input"][1]["call_id"],
            "openai-research-call-id",
        )
        self.assertEqual(fake_responses.requests[0]["tools"][0]["strict"], True)

    def test_rejects_incomplete_response(self) -> None:
        fake_responses = FakeResponses(
            [SimpleNamespace(status="incomplete", output=[], output_text="partial")]
        )
        provider = OpenAIProvider(
            self.settings,
            client=SimpleNamespace(responses=fake_responses),
        )

        with self.assertRaises(ProviderResponseError):
            provider.generate("Hello.", tools=[], instructions="Answer.")

    def test_normalizes_openai_sdk_failures(self) -> None:
        fake_responses = FakeResponses([OpenAIError("private diagnostic")])
        provider = OpenAIProvider(
            self.settings,
            client=SimpleNamespace(responses=fake_responses),
        )

        with self.assertRaises(ProviderError) as error:
            provider.generate(
                "Hello.",
                tools=[],
                instructions="Answer.",
            )

        self.assertNotIn("private diagnostic", str(error.exception))


if __name__ == "__main__":
    unittest.main()

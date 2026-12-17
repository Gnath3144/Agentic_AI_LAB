import json
import unittest

from agent import run_agent, validate_tool_arguments
from config import ProviderName, Settings
from unittest.mock import patch
from providers.base_provider import (
    ProviderAuthenticationError,
    ProviderTurn,
    ToolCall,
)


def settings(provider: ProviderName = "openai") -> Settings:
    return Settings(
        provider=provider,
        api_key=f"{provider}-test-key",
        model=f"{provider}-test-model",
        ai_timeout=30,
        ai_max_retries=2,
        ai_temperature=0.2,
        agent_max_iterations=4,
    )


def turn(
    *,
    text: str | None = None,
    calls: list[ToolCall] | None = None,
) -> ProviderTurn:
    return ProviderTurn(text=text, tool_calls=calls or [], state=object())


class FakeProvider:
    def __init__(self, turns: list[ProviderTurn]) -> None:
        self.turns = iter(turns)
        self.results = []
        self.requests = []

    def generate(self, prompt, *, tools, instructions):
        self.requests.append(("generate", prompt, tools, instructions))
        return next(self.turns)

    def continue_with_tools(self, turn, results, *, tools, instructions):
        self.requests.append(("continue", turn, results, tools, instructions))
        self.results.append(list(results))
        return next(self.turns)


class FailingProvider:
    def __init__(self) -> None:
        self.requests = []

    def generate(self, prompt, *, tools, instructions):
        self.requests.append(("generate", prompt, tools, instructions))
        raise ProviderAuthenticationError("Provider authentication failed.")

    def continue_with_tools(self, turn, results, *, tools, instructions):
        self.requests.append(("continue", turn, results, tools, instructions))
        raise AssertionError("Continuation must not follow a provider failure.")


class AgentTests(unittest.TestCase):
    @patch("providers.openai_provider.get_openai_client")
    @patch("providers.openai_provider.OpenAIProvider")
    @patch("providers.gemini_provider.GeminiProvider")
    def test_gemini_selection_does_not_initialize_openai(
        self, gemini_adapter_mock, openai_adapter_mock, openai_client_mock
    ) -> None:
        gemini_provider = FakeProvider([turn(text="Gemini response")])
        gemini_adapter_mock.return_value = gemini_provider

        result = run_agent("Test Gemini.", settings=settings("gemini"))

        self.assertEqual(result.provider, "gemini")
        self.assertEqual(result.answer, "Gemini response")
        gemini_adapter_mock.assert_called_once()
        openai_adapter_mock.assert_not_called()
        openai_client_mock.assert_not_called()

    def test_handles_multiple_tools_and_returns_final_answer(self) -> None:
        provider = FakeProvider(
            [
                turn(
                    calls=[
                        ToolCall(
                            "calc-call",
                            "calculate",
                            '{"expression":"(45000 * 18) / 100"}',
                        ),
                        ToolCall(
                            "research-call",
                            "search_research",
                            {"query": "Generative AI education risks"},
                        ),
                    ]
                ),
                turn(text="Final report"),
            ]
        )

        result = run_agent("Research and calculate.", provider=provider, settings=settings())

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.answer, "Final report")
        self.assertEqual(result.provider, "openai")
        self.assertEqual(result.tool_calls, 2)
        outputs = provider.results[0]
        self.assertEqual(outputs[0].call_id, "calc-call")
        self.assertEqual(outputs[0].result["result"], 8100)
        self.assertEqual(outputs[1].call_id, "research-call")
        self.assertEqual(
            outputs[1].result["source"],
            "local research dataset (not live internet research)",
        )

    def test_malformed_tool_arguments_are_returned_as_tool_errors(self) -> None:
        provider = FakeProvider(
            [
                turn(
                    calls=[
                        ToolCall("bad-json", "calculate", "{"),
                    ]
                ),
                turn(text="Recovered answer"),
            ]
        )

        result = run_agent("Calculate.", provider=provider, settings=settings())

        self.assertEqual(result.status, "completed")
        self.assertIn("valid JSON", provider.results[0][0].result["error"])

    def test_unknown_tool_is_rejected_without_execution(self) -> None:
        provider = FakeProvider(
            [
                turn(
                    calls=[
                        ToolCall("unknown-call-1", "execute_code", {}),
                        ToolCall("unknown-call-2", "execute_code", {}),
                    ]
                ),
                turn(text="Safe answer"),
            ]
        )

        with self.assertLogs("agent", level="WARNING") as logs:
            result = run_agent("Do something.", provider=provider, settings=settings())

        self.assertNotIn("execute_code", "\n".join(logs.output))
        self.assertEqual(result.status, "completed")
        self.assertEqual(
            provider.results[0][0].result,
            {"error": "The requested tool is not allowed."},
        )
        self.assertEqual(
            provider.results[0][1].result,
            {"error": "Repeated tool call suppressed."},
        )

    def test_repeated_tool_call_is_suppressed(self) -> None:
        repeated_call = ToolCall("call-1", "calculate", {"expression": "2 + 2"})
        provider = FakeProvider(
            [
                turn(calls=[repeated_call, ToolCall("call-2", "calculate", {"expression": "2 + 2"})]),
                turn(text="Done"),
            ]
        )

        run_agent("Calculate.", provider=provider, settings=settings())

        self.assertEqual(provider.results[0][0].result["result"], 4)
        self.assertEqual(
            provider.results[0][1].result,
            {"error": "Repeated tool call suppressed."},
        )

    def test_maximum_iterations_are_enforced(self) -> None:
        provider = FakeProvider(
            [turn(calls=[ToolCall("call-1", "calculate", {"expression": "1 + 1"})])]
        )

        result = run_agent(
            "Calculate.",
            provider=provider,
            settings=settings(),
            max_iterations=1,
        )

        self.assertEqual(result.status, "iteration_limit")
        self.assertEqual(result.tool_calls, 0)
        self.assertEqual(provider.results, [])

    def test_provider_failure_does_not_fall_back(self) -> None:
        provider = FailingProvider()

        with patch("agent.create_provider") as factory:
            with self.assertRaises(ProviderAuthenticationError):
                run_agent("Test.", provider=provider, settings=settings())

        factory.assert_not_called()

    def test_tool_argument_validation_rejects_extra_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            validate_tool_arguments(
                "calculate",
                {"expression": "1 + 1", "extra": True},
            )

    def test_result_payload_is_json_serializable(self) -> None:
        provider = FakeProvider(
            [
                turn(calls=[ToolCall("calc-call", "calculate", {"expression": "2 + 2"})]),
                turn(text="4"),
            ]
        )

        run_agent("Calculate.", provider=provider, settings=settings())

        json.dumps(provider.results[0][0].result)


if __name__ == "__main__":
    unittest.main()

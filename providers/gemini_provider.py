from typing import Any, Sequence

import httpx2
from google import genai
from google.genai import errors, types

from config import Settings, get_settings
from providers.base_provider import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTurn,
    ToolCall,
    ToolResult,
)
from tools.registry import ToolDefinition


def _tool_schema(tool: ToolDefinition) -> dict[str, Any]:
    parameters = {
        key: value
        for key, value in tool.parameters.items()
        if key != "additionalProperties"
    }
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": parameters,
    }


def get_gemini_client(settings: Settings | None = None) -> genai.Client:
    settings = settings or get_settings()
    if settings.provider != "gemini" or not settings.api_key:
        raise ValueError("Gemini client requested without selected-provider credentials.")
    return genai.Client(
        api_key=settings.api_key,
        http_options=types.HttpOptions(
            timeout=round(settings.ai_timeout * 1000),
            retry_options=types.HttpRetryOptions(
                attempts=settings.ai_max_retries + 1
            ),
        ),
    )


class GeminiProvider:
    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if self.settings.provider != "gemini":
            raise ValueError("GeminiProvider requires AI_PROVIDER=gemini.")
        self.client = client or get_gemini_client(self.settings)

    def _create(self, **request: Any) -> Any:
        try:
            return self.client.interactions.create(**request)
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in (401, 403):
                raise ProviderAuthenticationError(
                    "Gemini authentication failed. Check GEMINI_API_KEY."
                ) from exc
            if code == 429:
                raise ProviderRateLimitError(
                    "Gemini rate limit or quota reached. Check the account and retry."
                ) from exc
            raise ProviderError(
                f"Gemini API request failed (HTTP status: {code})."
            ) from exc
        except httpx2.TimeoutException as exc:
            raise ProviderTimeoutError("The Gemini request timed out.") from exc
        except httpx2.RequestError as exc:
            raise ProviderConnectionError(
                "Could not connect to Gemini. Check network connectivity."
            ) from exc

    def _normalize(self, interaction: Any) -> ProviderTurn:
        status = getattr(interaction, "status", None)
        if status in {"failed", "cancelled", "incomplete"}:
            raise ProviderResponseError(
                f"Gemini interaction did not complete successfully (status: {status})."
            )

        steps = getattr(interaction, "steps", None)
        if steps is None:
            steps = []
        if not isinstance(steps, list):
            raise ProviderResponseError("Gemini returned an unexpected interaction shape.")

        calls: list[ToolCall] = []
        for step in steps:
            if getattr(step, "type", None) != "function_call":
                continue
            call_id = getattr(step, "id", None)
            name = getattr(step, "name", None)
            if not isinstance(call_id, str) or not call_id:
                raise ProviderResponseError(
                    "Gemini returned a tool call without a call identifier."
                )
            if not isinstance(name, str) or not name:
                raise ProviderResponseError("Gemini returned a tool call without a name.")
            calls.append(
                ToolCall(
                    call_id=call_id,
                    name=name,
                    arguments=getattr(step, "arguments", None),
                )
            )

        text = getattr(interaction, "output_text", None)
        if not isinstance(text, str):
            text = None
        normalized_text = text.strip() if text else None
        return ProviderTurn(
            text=normalized_text or None,
            tool_calls=calls,
            state=interaction,
        )

    def generate(
        self,
        prompt: str,
        *,
        tools: Sequence[ToolDefinition],
        instructions: str,
    ) -> ProviderTurn:
        interaction = self._create(
            model=self.settings.model,
            input=prompt,
            system_instruction=instructions,
            generation_config={"temperature": self.settings.ai_temperature},
            tools=[_tool_schema(tool) for tool in tools],
        )
        return self._normalize(interaction)

    def continue_with_tools(
        self,
        turn: ProviderTurn,
        results: Sequence[ToolResult],
        *,
        tools: Sequence[ToolDefinition],
        instructions: str,
    ) -> ProviderTurn:
        interaction_id = getattr(turn.state, "id", None)
        if not isinstance(interaction_id, str) or not interaction_id:
            raise ProviderResponseError(
                "Gemini interaction is missing its identifier; cannot continue."
            )
        function_results = [
            {
                "type": "function_result",
                "name": result.name,
                "call_id": result.call_id,
                "result": result.result,
            }
            for result in results
        ]
        interaction = self._create(
            model=self.settings.model,
            previous_interaction_id=interaction_id,
            input=function_results,
            system_instruction=instructions,
            generation_config={"temperature": self.settings.ai_temperature},
            tools=[_tool_schema(tool) for tool in tools],
        )
        return self._normalize(interaction)

import json
from typing import Any, Sequence

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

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

_cached_client: OpenAI | None = None
_cached_settings: Settings | None = None


def get_openai_client(settings: Settings | None = None) -> OpenAI:
    global _cached_client, _cached_settings
    settings = settings or get_settings()
    if settings.provider != "openai" or not settings.api_key:
        raise ValueError("OpenAI client requested without selected-provider credentials.")
    if _cached_client is None or _cached_settings != settings:
        options: dict[str, Any] = {
            "api_key": settings.api_key,
            "timeout": settings.ai_timeout,
            "max_retries": settings.ai_max_retries,
        }
        if settings.openai_base_url:
            options["base_url"] = settings.openai_base_url
        _cached_client = OpenAI(**options)
        _cached_settings = settings
    return _cached_client


def clear_openai_client_cache() -> None:
    global _cached_client, _cached_settings
    _cached_client = None
    _cached_settings = None


def _tool_schema(tool: ToolDefinition) -> dict[str, Any]:
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
        "strict": True,
    }


class OpenAIProvider:
    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if self.settings.provider != "openai":
            raise ValueError("OpenAIProvider requires AI_PROVIDER=openai.")
        self.client = client or get_openai_client(self.settings)

    def _create(self, **request: Any) -> Any:
        try:
            return self.client.responses.create(**request)
        except AuthenticationError as exc:
            raise ProviderAuthenticationError(
                "OpenAI authentication failed. Check OPENAI_API_KEY."
            ) from exc
        except RateLimitError as exc:
            raise ProviderRateLimitError(
                "OpenAI rate limit or quota reached. Check the account and retry."
            ) from exc
        except APITimeoutError as exc:
            raise ProviderTimeoutError("The OpenAI request timed out.") from exc
        except APIConnectionError as exc:
            raise ProviderConnectionError(
                "Could not connect to OpenAI. Check network connectivity."
            ) from exc
        except OpenAIError as exc:
            raise ProviderError(
                "The OpenAI API request failed. Check the API response."
            ) from exc

    def _normalize(self, response: Any) -> ProviderTurn:
        status = getattr(response, "status", "completed")
        if status != "completed":
            raise ProviderResponseError(
                f"OpenAI response did not complete successfully (status: {status})."
            )

        output = getattr(response, "output", None)
        if not isinstance(output, list):
            raise ProviderResponseError("OpenAI returned an unexpected response shape.")

        calls: list[ToolCall] = []
        for item in output:
            if getattr(item, "type", None) != "function_call":
                continue
            call_id = getattr(item, "call_id", None)
            name = getattr(item, "name", None)
            if not isinstance(call_id, str) or not call_id:
                raise ProviderResponseError(
                    "OpenAI returned a tool call without a call identifier."
                )
            if not isinstance(name, str) or not name:
                raise ProviderResponseError("OpenAI returned a tool call without a name.")
            calls.append(
                ToolCall(
                    call_id=call_id,
                    name=name,
                    arguments=getattr(item, "arguments", None),
                )
            )

        text = getattr(response, "output_text", None)
        if not isinstance(text, str):
            text = None
        normalized_text = text.strip() if text else None
        return ProviderTurn(
            text=normalized_text or None,
            tool_calls=calls,
            state=response,
        )

    def generate(
        self,
        prompt: str,
        *,
        tools: Sequence[ToolDefinition],
        instructions: str,
    ) -> ProviderTurn:
        response = self._create(
            model=self.settings.model,
            input=prompt,
            instructions=instructions,
            tools=[_tool_schema(tool) for tool in tools],
            tool_choice="auto",
            parallel_tool_calls=True,
            temperature=self.settings.ai_temperature,
        )
        return self._normalize(response)

    def continue_with_tools(
        self,
        turn: ProviderTurn,
        results: Sequence[ToolResult],
        *,
        tools: Sequence[ToolDefinition],
        instructions: str,
    ) -> ProviderTurn:
        response_id = getattr(turn.state, "id", None)
        if not isinstance(response_id, str) or not response_id:
            raise ProviderResponseError(
                "OpenAI response is missing its identifier; cannot continue the interaction."
            )
        tool_outputs = [
            {
                "type": "function_call_output",
                "call_id": result.call_id,
                "output": json.dumps(result.result, ensure_ascii=False),
            }
            for result in results
        ]
        response = self._create(
            model=self.settings.model,
            previous_response_id=response_id,
            input=tool_outputs,
            instructions=instructions,
            tools=[_tool_schema(tool) for tool in tools],
            tool_choice="auto",
            parallel_tool_calls=True,
            temperature=self.settings.ai_temperature,
        )
        return self._normalize(response)

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from tools.registry import ToolDefinition


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: object


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    result: object


@dataclass(frozen=True)
class ProviderTurn:
    text: str | None
    tool_calls: list[ToolCall]
    state: Any = field(repr=False)


class Provider(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        tools: Sequence[ToolDefinition],
        instructions: str,
    ) -> ProviderTurn: ...

    def continue_with_tools(
        self,
        turn: ProviderTurn,
        results: Sequence[ToolResult],
        *,
        tools: Sequence[ToolDefinition],
        instructions: str,
    ) -> ProviderTurn: ...


class ProviderError(RuntimeError):
    """Base class for provider-specific failures normalized by the adapters."""


class ProviderAuthenticationError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    pass


class ProviderTimeoutError(ProviderError):
    pass


class ProviderConnectionError(ProviderError):
    pass


class ProviderResponseError(ProviderError):
    pass


class ProviderUnavailableError(ProviderError):
    pass

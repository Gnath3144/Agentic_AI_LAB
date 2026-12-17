import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from config import Settings, get_settings
from providers.base_provider import (
    Provider,
    ProviderError,
    ProviderResponseError,
    ToolCall,
    ToolResult,
)
from providers.provider_factory import create_provider
from tools.registry import TOOL_REGISTRY

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = 12
MAX_TOOL_ARGUMENT_LENGTH = 2_048

SYSTEM_INSTRUCTIONS = (
    "You are a research assistant. Use the calculator for arithmetic and "
    "search_research for findings in the local research dataset. The research "
    "tool is not live internet research. Do not invent sources or citations. "
    "When relevant, distinguish local retrieved findings, calculations, and "
    "your conclusions."
)


class AgentExecutionError(ProviderError):
    """Compatibility exception for failures surfaced by the shared agent."""


@dataclass(frozen=True)
class AgentResult:
    answer: str
    status: Literal["completed", "iteration_limit", "tool_call_limit"]
    iterations: int
    tool_calls: int
    provider: str


def _arguments_object(raw_arguments: object) -> dict[str, Any]:
    if isinstance(raw_arguments, str):
        if len(raw_arguments) > MAX_TOOL_ARGUMENT_LENGTH:
            raise ValueError("Tool arguments exceed the supported length.")
        try:
            raw_arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ValueError("Tool arguments are not valid JSON.") from exc
    if not isinstance(raw_arguments, Mapping):
        raise ValueError("Tool arguments must be a JSON object.")
    return dict(raw_arguments)


def validate_tool_arguments(name: str, raw_arguments: object) -> dict[str, Any]:
    definition = TOOL_REGISTRY.get(name)
    if definition is None:
        raise ValueError("The requested tool is not allowed.")

    arguments = _arguments_object(raw_arguments)
    parameters = definition.parameters
    properties = parameters["properties"]
    required = set(parameters.get("required", []))
    provided = set(arguments)
    if required - provided:
        raise ValueError("Tool arguments are missing required fields.")
    if not parameters.get("additionalProperties", True) and provided - set(properties):
        raise ValueError("Tool arguments contain unsupported fields.")

    for argument_name, value in arguments.items():
        schema = properties.get(argument_name)
        if schema is None:
            continue
        expected_type = schema.get("type")
        if expected_type == "string" and (
            not isinstance(value, str) or not value.strip()
        ):
            raise ValueError(f"{argument_name} must be a non-empty string.")
        max_length = definition.parameter_limits.get(argument_name)
        if max_length is not None and len(value) > max_length:
            raise ValueError(f"{argument_name} exceeds the supported length.")
    return arguments


def _fingerprint(call: ToolCall) -> str:
    try:
        arguments = _arguments_object(call.arguments)
    except ValueError:
        arguments = call.arguments
    return json.dumps(
        {"name": call.name, "arguments": arguments},
        sort_keys=True,
        default=str,
        ensure_ascii=True,
    )


def _run_tool(call: ToolCall) -> object:
    try:
        definition = TOOL_REGISTRY[call.name]
        arguments = validate_tool_arguments(call.name, call.arguments)
        return definition.implementation(**arguments)
    except ValueError as exc:
        logger.warning(
            "Tool %s failed validation or execution (%s).",
            call.name,
            type(exc).__name__,
        )
        return {"error": str(exc)}
    except OSError as exc:
        logger.warning(
            "Tool %s failed validation or execution (%s).",
            call.name,
            type(exc).__name__,
        )
        return {"error": "The local research data could not be read."}


def _tool_results(
    calls: Sequence[ToolCall],
    *,
    seen_calls: set[str],
) -> list[ToolResult]:
    call_ids = [call.call_id for call in calls]
    if any(not call_id for call_id in call_ids) or len(set(call_ids)) != len(call_ids):
        raise ProviderResponseError("Provider returned missing or duplicate tool call IDs.")

    results = []
    for call in calls:
        fingerprint = _fingerprint(call)
        if fingerprint in seen_calls:
            logger.warning("Suppressed a repeated tool call.")
            result: object = {"error": "Repeated tool call suppressed."}
        else:
            seen_calls.add(fingerprint)
            if call.name not in TOOL_REGISTRY:
                logger.warning("Rejected an unregistered tool call.")
                result = {"error": "The requested tool is not allowed."}
            else:
                result = _run_tool(call)
        results.append(ToolResult(call_id=call.call_id, name=call.name, result=result))
    return results


def run_agent(
    goal: str,
    *,
    provider: Provider | None = None,
    settings: Settings | None = None,
    max_iterations: int | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS,
) -> AgentResult:
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("Provide a non-empty research goal.")
    if max_tool_calls < 1:
        raise ValueError("max_tool_calls must be at least one.")

    settings = settings or get_settings()
    iteration_limit = (
        settings.agent_max_iterations if max_iterations is None else max_iterations
    )
    if not 1 <= iteration_limit <= 100:
        raise ValueError("max_iterations must be between 1 and 100.")

    active_provider = provider or create_provider(settings)
    tool_definitions = tuple(TOOL_REGISTRY.values())
    turn = active_provider.generate(
        goal.strip(),
        tools=tool_definitions,
        instructions=SYSTEM_INSTRUCTIONS,
    )
    seen_calls: set[str] = set()
    calls_handled = 0

    for iteration in range(1, iteration_limit + 1):
        if not turn.tool_calls:
            answer = (turn.text or "").strip()
            if not answer:
                raise ProviderResponseError("Provider returned no final answer.")
            logger.info(
                "Agent completed using %s after %d iteration(s) and %d tool call(s).",
                settings.provider,
                iteration,
                calls_handled,
            )
            return AgentResult(
                answer=answer,
                status="completed",
                iterations=iteration,
                tool_calls=calls_handled,
                provider=settings.provider,
            )

        if iteration == iteration_limit:
            logger.warning("Agent reached the maximum iteration limit.")
            return AgentResult(
                answer="Task stopped because the maximum iteration limit was reached.",
                status="iteration_limit",
                iterations=iteration,
                tool_calls=calls_handled,
                provider=settings.provider,
            )
        if calls_handled + len(turn.tool_calls) > max_tool_calls:
            logger.warning("Agent reached the maximum tool-call limit.")
            return AgentResult(
                answer="Task stopped because the maximum tool-call limit was reached.",
                status="tool_call_limit",
                iterations=iteration,
                tool_calls=calls_handled,
                provider=settings.provider,
            )

        results = _tool_results(turn.tool_calls, seen_calls=seen_calls)
        calls_handled += len(turn.tool_calls)
        turn = active_provider.continue_with_tools(
            turn,
            results,
            tools=tool_definitions,
            instructions=SYSTEM_INSTRUCTIONS,
        )

    raise ProviderResponseError("Agent stopped unexpectedly before producing a result.")

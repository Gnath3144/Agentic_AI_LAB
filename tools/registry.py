from dataclasses import dataclass
from typing import Any, Callable

from tools.calculator import calculate
from tools.research import search_research


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    implementation: Callable[..., object]
    parameter_limits: dict[str, int]


TOOL_REGISTRY: dict[str, ToolDefinition] = {
    "calculate": ToolDefinition(
        name="calculate",
        description="Evaluate a bounded arithmetic expression.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression to calculate.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        implementation=calculate,
        parameter_limits={"expression": 256},
    ),
    "search_research": ToolDefinition(
        name="search_research",
        description="Search the local research dataset, not the internet.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Topic or keywords to find in local research data.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        implementation=search_research,
        parameter_limits={"query": 500},
    ),
}

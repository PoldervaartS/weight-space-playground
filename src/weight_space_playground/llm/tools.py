import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from openai.types.responses import FunctionToolParam

ToolHandler = Callable[[dict[str, Any]], object]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def as_openai_tool(self) -> FunctionToolParam:
        return FunctionToolParam(
            type="function",
            name=self.name,
            description=self.description,
            parameters=self.parameters,
            strict=True,
        )


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool.name):
            raise ValueError(f"Invalid tool name: {tool.name!r}")
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def openai_tools(self) -> list[FunctionToolParam]:
        return [tool.as_openai_tool() for tool in self._tools.values()]

    def execute(self, name: str, arguments_json: str) -> str:
        try:
            tool = self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Model requested unregistered tool: {name}") from exc

        try:
            arguments = json.loads(arguments_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON arguments for tool {name}") from exc
        if not isinstance(arguments, dict):
            raise ValueError(f"Arguments for tool {name} must be a JSON object")

        result = tool.handler(arguments)
        return json.dumps(result, allow_nan=False)

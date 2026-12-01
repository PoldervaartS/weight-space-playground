import json
from typing import Any

from openai import OpenAI
from openai.types.responses import ResponseInputItemParam
from openai.types.responses.response_input_item_param import FunctionCallOutput

from weight_space_playground.llm.tools import ToolRegistry
from weight_space_playground.llm.trace import ToolTrace


class OpenAIProvider:
    def __init__(self, model: str, max_tool_rounds: int = 12) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")
        if max_tool_rounds < 1:
            raise ValueError("max_tool_rounds must be at least 1")
        self.model = model
        self.max_tool_rounds = max_tool_rounds
        self._client = OpenAI()

    def respond(
        self,
        prompt: str,
        instructions: str,
        tools: ToolRegistry,
        trace: ToolTrace | None = None,
        model_description: dict[str, Any] | None = None,
    ) -> str:
        if trace is None:
            trace = ToolTrace.create()
        tool_definitions = tools.openai_tools()
        max_responses = self.max_tool_rounds + 1
        response_number = 1
        trace.record(
            "run_started",
            model=self.model,
            max_tool_rounds=self.max_tool_rounds,
        )
        initial_input = prompt
        if model_description is not None:
            initial_input = (
                "Current model structure and parameter description:\n"
                f"{json.dumps(model_description, indent=2)}\n\n"
                f"Task:\n{prompt}"
            )

        try:
            print(f"Model response {response_number} of {max_responses}")
            response = self._client.responses.create(
                model=self.model,
                instructions=instructions,
                input=initial_input,
                tools=tool_definitions,
                parallel_tool_calls=True,
            )

            while True:
                tool_calls = [
                    item for item in response.output if item.type == "function_call"
                ]
                trace.record(
                    "model_response",
                    step=response_number,
                    total_responses=max_responses,
                    response_id=response.id,
                    final=not tool_calls,
                    tool_calls=[
                        {
                            "call_id": call.call_id,
                            "name": call.name,
                            "arguments": _decode_arguments(call.arguments),
                        }
                        for call in tool_calls
                    ],
                )
                if not tool_calls:
                    if not response.output_text:
                        raise RuntimeError(
                            "OpenAI response contained no text or tool calls"
                        )
                    trace.record("run_completed", response_count=response_number)
                    return response.output_text
                if response_number == max_responses:
                    raise RuntimeError(
                        f"OpenAI exceeded the limit of {self.max_tool_rounds} tool rounds"
                    )

                tool_names = ", ".join(call.name for call in tool_calls)
                print(f"Calling tool(s) at response {response_number}: {tool_names}")
                tool_outputs: list[ResponseInputItemParam] = []
                for call in tool_calls:
                    try:
                        output = tools.execute(call.name, call.arguments)
                    except Exception as error:
                        trace.record(
                            "tool_result",
                            step=response_number,
                            call_id=call.call_id,
                            name=call.name,
                            status="error",
                            error_type=type(error).__name__,
                            error=str(error),
                        )
                        raise

                    trace.record(
                        "tool_result",
                        step=response_number,
                        call_id=call.call_id,
                        name=call.name,
                        status="success",
                        result=json.loads(output),
                    )
                    tool_outputs.append(
                        FunctionCallOutput(
                            type="function_call_output",
                            call_id=call.call_id,
                            output=output,
                        )
                    )

                response_number += 1
                print(f"Model response {response_number} of {max_responses}")
                response = self._client.responses.create(
                    model=self.model,
                    instructions=instructions,
                    input=tool_outputs,
                    tools=tool_definitions,
                    previous_response_id=response.id,
                    parallel_tool_calls=True,
                )
        except Exception as error:
            trace.record(
                "run_failed",
                response_count=response_number,
                error_type=type(error).__name__,
                error=str(error),
            )
            raise


def _decode_arguments(arguments: str) -> object:
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return {"raw": arguments}

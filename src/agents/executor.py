import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from src.schemas import Subtask
from src.tools.registry import ToolRegistry, build_default_registry
from src.llm import generate_with_fallback

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_GENAI_API_KEY"))


def run_specialist_subtask(
    subtask: Subtask,
    registry: ToolRegistry,
    max_turns: int = 5,
) -> str:
    """Execute a single Subtask using a bounded multi-turn tool-calling loop."""
    allowed_tools = registry.get_tools_for_specialist(subtask.assigned_specialist)

    system_prompt = (
        f"You are an expert {subtask.assigned_specialist} agent. "
        "Use your assigned tools efficiently (1 to 2 tool calls maximum). "
        "As soon as you have the needed facts or execution output, stop calling tools "
        "and write a clear, concise final answer."
    )

    # Disable automatic SDK execution so our ToolRegistry controls permissions & logging
    config = types.GenerateContentConfig(
        system_instruction=(
            f"You are an expert {subtask.assigned_specialist} agent. "
            "Use your assigned tools to complete the subtask accurately. "
            "Once you have gathered enough information or completed the action, "
            "provide a clear, concise final summary."
        ),
        tools=allowed_tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )

    # Maintain explicit conversation history for this isolated subtask
    messages: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"Task: {subtask.title}\nInstructions: {subtask.instructions}")],
        )
    ]

    

    for turn in range(1, max_turns + 1):
        response = generate_with_fallback(contents=messages, config=config)

        # Append the model's response (which may contain text and/or function calls)
        model_content = response.candidates[0].content
        messages.append(model_content)

        # If the model made no tool calls, it has finished reasoning and produced the final answer
        if not response.function_calls:
            return response.text or "Subtask completed."

        # Otherwise, execute every requested tool through our ToolRegistry
        tool_response_parts: list[types.Part] = []
        for call in response.function_calls:
            print(f"[Turn {turn}] {subtask.assigned_specialist} calling -> {call.name}({call.args})")
            result_str = registry.execute(
                tool_name=call.name,
                specialist=subtask.assigned_specialist,
                args=dict(call.args),
            )
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": result_str},
                )
            )

        # Feed tool outputs back to the model for the next turn
        messages.append(types.Content(role="user", parts=tool_response_parts))

    return "Max tool-calling turns reached before final synthesis."


if __name__ == "__main__":
    registry = build_default_registry()

    sample_task = Subtask(
        step_id=1,
        title="Calculate compound growth and save summary",
        assigned_specialist="coder",
        instructions=(
            "Use Python to compute the exact value of $10,000 invested at 8.5% annual "
            "interest compounded monthly for 7 years, then save the breakdown to 'growth.txt'."
        ),
    )

    final_output = run_specialist_subtask(sample_task, registry)
    print("\n--- FINAL AGENT OUTPUT ---")
    print(final_output)

    print("\n--- REGISTRY AUDIT LOGS ---")
    for log in registry.audit_logs:
        print(log.model_dump_json())
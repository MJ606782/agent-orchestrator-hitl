import os
from dotenv import load_dotenv
from google import genai
from src.llm import generate_with_fallback
from src.schemas import ExecutionPlan

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_GENAI_API_KEY"))

SUPERVISOR_PROMPT = """
You are a Supervisor Agent that breaks complex user requests into an ordered execution DAG.
Assign each subtask to the best specialist: researcher, coder, analyst, or writer.
Flag `requires_human_approval=True` for any risky, irreversible, or low-confidence step.
"""


def create_plan(user_goal: str, past_experiences: list[str] | None = None) -> ExecutionPlan:
    memory_block = ""
    if past_experiences:
        joined = "\n\n---\n\n".join(past_experiences)
        memory_block = f"\n\nRelevant Past Executions from Long-Term Memory:\n{joined}\n"

    response = generate_with_fallback(
        contents=f"{SUPERVISOR_PROMPT}{memory_block}\nUser Goal: {user_goal}",
        config={
            "response_mime_type": "application/json",
            "response_schema": ExecutionPlan,
            "temperature": 0.2,
        },
    )
    return ExecutionPlan.model_validate_json(response.text)


if __name__ == "__main__":
    goal = (
        "Research the top 3 open-source vector databases, write a Python benchmark "
        "script comparing their query latency, and email the final report to my team."
    )
    plan = create_plan(goal)
    print(plan.model_dump_json(indent=2))
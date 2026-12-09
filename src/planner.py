import os
from dotenv import load_dotenv
from google import genai
from schemas import ExecutionPlan

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_GENAI_API_KEY"))

SUPERVISOR_PROMPT = """
You are a Supervisor Agent that breaks complex user requests into an ordered execution DAG.
Assign each subtask to the best specialist: researcher, coder, analyst, or writer.
Flag `requires_human_approval=True` for any risky, irreversible, or low-confidence step.
"""
s

def create_plan(user_goal: str) -> ExecutionPlan:
    response = client.models.generate_content(
        model=os.getenv("MODEL_NAME", "gemini-2.5-flash"),
        contents=f"{SUPERVISOR_PROMPT}\n\nUser Goal: {user_goal}",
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
import os
from dotenv import load_dotenv
from google import genai
from src.schemas import ReviewResult, Subtask
from src.llm import generate_with_fallback

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_GENAI_API_KEY"))

REVIEWER_PROMPT = """
You are a strict Quality Assurance Reviewer Agent.
Evaluate whether the specialist's output accurately and completely satisfies the assigned subtask.
- Set `passed=True` only if all requirements in the instructions were met without fabricated facts or missing steps.
- If `passed=False`, write concrete, actionable feedback explaining exactly what the specialist must fix.
"""


def review_subtask_output(subtask: Subtask, specialist_output: str) -> ReviewResult:
    """Grade a specialist's output against the subtask instructions."""
    prompt = (
        f"{REVIEWER_PROMPT}\n\n"
        f"Subtask Title: {subtask.title}\n"
        f"Assigned Specialist: {subtask.assigned_specialist}\n"
        f"Instructions: {subtask.instructions}\n\n"
        f"Specialist Output:\n{specialist_output}"
    )

    response = generate_with_fallback(
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": ReviewResult,
            "temperature": 0.1,
        },
    )
    return ReviewResult.model_validate_json(response.text)
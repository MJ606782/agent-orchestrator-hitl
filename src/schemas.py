from typing import Literal
from pydantic import BaseModel, Field


class Subtask(BaseModel):
    step_id: int = Field(..., description="Sequential step number starting at 1")
    title: str = Field(..., description="Short action title for this subtask")
    assigned_specialist: Literal["researcher", "coder", "analyst", "writer"]
    instructions: str = Field(..., description="Detailed prompt for the specialist")
    depends_on: list[int] = Field(
        default_factory=list,
        description="List of step_ids that must complete before this step runs",
    )
    requires_human_approval: bool = Field(
        default=False,
        description="True if this action modifies external state, spends money, or has low certainty",
    )


class ExecutionPlan(BaseModel):
    goal: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    subtasks: list[Subtask]

#ToolCallLog
class ToolCallLog(BaseModel):
    tool_name: str
    specialist: str
    arguments: dict
    output: str
    success: bool
    latency_ms: float

#Reviewer agent
class ReviewResult(BaseModel):
    passed: bool = Field(
        ..., description="True only if the output completely and accurately satisfies the subtask instructions"
    )
    score: float = Field(..., ge=0.0, le=1.0, description="Quality score from 0.0 to 1.0")
    feedback: str = Field(
        ..., description="Specific actionable feedback if passed is False, or brief confirmation if True"
    )
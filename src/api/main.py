import asyncio
import uuid
from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.graph import REGISTRY, build_orchestrator_graph
from src.observability import TRACE_STORE, trace_step

app = FastAPI(
    title="Multi-Agent Orchestrator with HITL",
    description="LangGraph multi-agent orchestration engine with ChromaDB memory, OpenTelemetry tracing, and HITL gates.",
    version="1.0.0",
)

# Shared compiled graph instance backed by checkpoints.db
GRAPH = build_orchestrator_graph()


class TaskCreateRequest(BaseModel):
    goal: str = Field(..., min_length=5, description="Complex objective for the Supervisor to decompose and execute")


class ApprovalRequest(BaseModel):
    approved: bool
    notes: str = ""


def _invoke_graph(payload, config: dict):
    with trace_step("workflow.invoke", {"thread_id": config["configurable"]["thread_id"]}):
        return GRAPH.invoke(payload, config=config)


def _format_thread_state(thread_id: str) -> dict:
    """Read live graph state and any pending HITL interrupt payload from checkpoints.db."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = GRAPH.get_state(config)

    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    values = snapshot.values
    plan = values.get("plan")

    # Check if LangGraph is currently frozen at an interrupt()
    pending_interrupt = None
    for task in snapshot.tasks:
        if getattr(task, "interrupts", None):
            pending_interrupt = task.interrupts[0].value
            break

    if pending_interrupt:
        status = "waiting_for_approval"
    elif snapshot.next:
        status = "running"
    else:
        status = "completed"

    return {
        "thread_id": thread_id,
        "status": status,
        "user_goal": values.get("user_goal", ""),
        "current_step_idx": values.get("current_step_idx", 0),
        "plan": plan.model_dump() if plan else None,
        "completed_outputs": values.get("completed_outputs", {}),
        "final_answer": values.get("final_answer", ""),
        "pending_approval": pending_interrupt,
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/tasks")
async def create_task(request: TaskCreateRequest):
    """Start a new multi-agent workflow and run until completion or an HITL interrupt."""
    thread_id = f"task-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "user_goal": request.goal,
        "plan": None,
        "current_step_idx": 0,
        "completed_outputs": {},
        "current_output": "",
        "review_feedback": "",
        "retry_count": 0,
        "final_answer": "",
    }

    # Run synchronous LLM/graph calls in a worker thread so FastAPI's event loop stays responsive
    await asyncio.to_thread(_invoke_graph, initial_state, config)
    return _format_thread_state(thread_id)


@app.get("/tasks/{thread_id}")
def get_task(thread_id: str):
    """Fetch the current state, plan, outputs, or pending approval payload for a workflow."""
    return _format_thread_state(thread_id)


@app.post("/tasks/{thread_id}/approve")
async def approve_task(thread_id: str, decision: ApprovalRequest):
    """Resume a workflow paused at an HITL interrupt with a human approve/reject decision."""
    current = _format_thread_state(thread_id)
    if current["status"] != "waiting_for_approval":
        raise HTTPException(
            status_code=400,
            detail=f"Thread '{thread_id}' is not awaiting approval (status={current['status']}).",
        )

    config = {"configurable": {"thread_id": thread_id}}
    resume_cmd = Command(resume={"approved": decision.approved, "notes": decision.notes})
    await asyncio.to_thread(_invoke_graph, resume_cmd, config)
    return _format_thread_state(thread_id)


@app.get("/telemetry")
def get_telemetry():
    """Return OpenTelemetry spans and ToolRegistry audit logs for observability."""
    return {
        "spans": TRACE_STORE.spans[-50:],
        "tool_audit_logs": [log.model_dump() for log in REGISTRY.audit_logs[-50:]],
    }
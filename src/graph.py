import sqlite3
from typing import Literal, TypedDict
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agents.executor import run_specialist_subtask
from src.agents.reviewer import review_subtask_output
from src.planner import create_plan
from src.schemas import ExecutionPlan, Subtask
from src.tools.registry import build_default_registry
from src.memory.long_term import LongTermMemory
from src.observability import trace_step

MEMORY = LongTermMemory()
# Shared tool registry across specialist executions
REGISTRY = build_default_registry()
MAX_RETRIES_PER_STEP = 2


class OrchestratorState(TypedDict):
    """Single source of truth passed between every node in the graph."""
    user_goal: str
    plan: ExecutionPlan | None
    current_step_idx: int
    completed_outputs: dict[int, str]
    current_output: str
    review_feedback: str
    retry_count: int
    final_answer: str


# --- GRAPH NODES ---

def plan_node(state: OrchestratorState) -> dict:
    """Node 1: Supervisor recalls similar past runs and decomposes the goal."""
    with trace_step("node.planner", {"goal": state["user_goal"][:100]}):
        print("\n[Memory] Querying ChromaDB for similar past executions...")
        past_runs = MEMORY.recall_similar(state["user_goal"], top_k=2)
        print(f"[Memory] Retrieved {len(past_runs)} relevant past execution(s).")

        print("[Supervisor] Decomposing goal into execution plan...")
        plan = create_plan(state["user_goal"], past_experiences=past_runs)
        print(f"[Supervisor] Created {len(plan.subtasks)} subtasks (confidence: {plan.confidence_score:.2f}).")
        return {
            "plan": plan,
            "current_step_idx": 0,
            "completed_outputs": {},
            "current_output": "",
            "review_feedback": "",
            "retry_count": 0,
        }


def approval_gate_node(state: OrchestratorState) -> dict:
    """Node 2: Pauses execution via interrupt() if the current subtask is high-risk."""
    plan = state["plan"]
    idx = state["current_step_idx"]
    subtask = plan.subtasks[idx]

    with trace_step(
        "node.approval_gate",
        {"step_id": subtask.step_id, "specialist": subtask.assigned_specialist},
    ) as span:
        needs_pause = subtask.requires_human_approval or (idx == 0 and plan.confidence_score < 0.7)
        span.set_attribute("paused_for_hitl", needs_pause)

        if not needs_pause:
            return {}

        # Freeze graph execution here and surface payload to the caller
        human_decision = interrupt(
            {
                "step_id": subtask.step_id,
                "title": subtask.title,
                "specialist": subtask.assigned_specialist,
                "instructions": subtask.instructions,
                "message": "Approval required before executing this subtask.",
            }
        )

        # Execution resumes here when Command(resume=...) is called
        if not human_decision.get("approved", False):
            reason = human_decision.get("notes", "Rejected by human operator.")
            updated_outputs = dict(state["completed_outputs"])
            updated_outputs[subtask.step_id] = f"[BLOCKED BY HUMAN]: {reason}"
            print(f"[HITL] Step {subtask.step_id} rejected. Skipping execution.")
            return {
                "completed_outputs": updated_outputs,
                "current_step_idx": idx + 1,
                "retry_count": 0,
                "review_feedback": "",
            }

        print(f"[HITL] Step {subtask.step_id} approved by human operator.")
        return {}


def execute_node(state: OrchestratorState) -> dict:
    """Node 3: Runs the assigned specialist with context from prior dependent steps."""
    plan = state["plan"]
    subtask = plan.subtasks[state["current_step_idx"]]
    attempt_num = state["retry_count"] + 1

    with trace_step(
        "node.execute",
        {
            "step_id": subtask.step_id,
            "specialist": subtask.assigned_specialist,
            "attempt": attempt_num,
        },
    ):
        dep_context_lines = []
        for dep_id in subtask.depends_on:
            if dep_id in state["completed_outputs"]:
                dep_context_lines.append(
                    f"--- Output from Step {dep_id} ---\n{state['completed_outputs'][dep_id]}"
                )

        enriched_instructions = subtask.instructions
        if dep_context_lines:
            enriched_instructions += "\n\nContext from completed prerequisite steps:\n" + "\n\n".join(dep_context_lines)

        if state["review_feedback"]:
            enriched_instructions += (
                f"\n\nIMPORTANT - Your previous attempt was rejected by the Reviewer. "
                f"Fix these issues:\n{state['review_feedback']}"
            )

        enriched_subtask = Subtask(
            step_id=subtask.step_id,
            title=subtask.title,
            assigned_specialist=subtask.assigned_specialist,
            instructions=enriched_instructions,
            depends_on=subtask.depends_on,
            requires_human_approval=subtask.requires_human_approval,
        )

        print(
            f"\n[Executor] Running Step {subtask.step_id}/{len(plan.subtasks)}: "
            f"'{subtask.title}' ({subtask.assigned_specialist}, attempt {attempt_num})"
        )
        output = run_specialist_subtask(enriched_subtask, REGISTRY)
        return {"current_output": output}


def review_node(state: OrchestratorState) -> dict:
    """Node 4: Reviewer grades specialist output and decides whether to accept or retry."""
    plan = state["plan"]
    idx = state["current_step_idx"]
    subtask = plan.subtasks[idx]

    with trace_step(
        "node.review",
        {"step_id": subtask.step_id, "specialist": subtask.assigned_specialist},
    ) as span:
        review = review_subtask_output(subtask, state["current_output"])
        span.set_attribute("passed", review.passed)
        span.set_attribute("score", review.score)

        print(f"[Reviewer] Step {subtask.step_id} -> passed={review.passed} (score={review.score:.2f})")

        if review.passed or state["retry_count"] >= MAX_RETRIES_PER_STEP:
            if not review.passed:
                print(f"[Reviewer] Max retries reached for Step {subtask.step_id}; accepting best output.")
            updated_outputs = dict(state["completed_outputs"])
            updated_outputs[subtask.step_id] = state["current_output"]
            return {
                "completed_outputs": updated_outputs,
                "current_step_idx": idx + 1,
                "retry_count": 0,
                "review_feedback": "",
            }

        print(f"[Reviewer] Rejecting Step {subtask.step_id}. Feedback: {review.feedback}")
        return {
            "retry_count": state["retry_count"] + 1,
            "review_feedback": review.feedback,
        }


def synthesize_node(state: OrchestratorState) -> dict:
    """Node 5: Compiles final deliverable and saves experience to long-term memory."""
    plan = state["plan"]

    with trace_step("node.synthesize", {"total_steps": len(plan.subtasks)}):
        sections = [f"# Execution Summary: {plan.goal}\n"]
        plan_lines = []
        for subtask in plan.subtasks:
            result = state["completed_outputs"].get(subtask.step_id, "No output recorded.")
            sections.append(f"## Step {subtask.step_id}: {subtask.title} ({subtask.assigned_specialist})\n{result}")
            plan_lines.append(f"- Step {subtask.step_id} ({subtask.assigned_specialist}): {subtask.title}")

        final_report = "\n\n".join(sections)

        MEMORY.save_experience(
            goal=plan.goal,
            plan_summary="\n".join(plan_lines),
            final_answer=final_report,
        )
        print("[Memory] Saved completed execution plan to ChromaDB.")
        return {"final_answer": final_report}


# --- CONDITIONAL ROUTING EDGES ---

def route_after_approval(state: OrchestratorState) -> Literal["execute", "approval_gate", "synthesize"]:
    plan = state["plan"]
    # If human rejected the step, approval_gate already incremented current_step_idx
    if state["current_step_idx"] >= len(plan.subtasks):
        return "synthesize"
    return "execute"


def route_after_review(state: OrchestratorState) -> Literal["execute", "approval_gate", "synthesize"]:
    # Non-empty review_feedback means review failed and retries remain
    if state["review_feedback"]:
        return "execute"
    if state["current_step_idx"] < len(state["plan"].subtasks):
        return "approval_gate"
    return "synthesize"


# --- GRAPH COMPILATION ---

def build_orchestrator_graph(db_path: str = "checkpoints.db"):
    """Compile the multi-agent StateGraph backed by persistent SQLite checkpoints."""
    builder = StateGraph(OrchestratorState)

    builder.add_node("planner", plan_node)
    builder.add_node("approval_gate", approval_gate_node)
    builder.add_node("execute", execute_node)
    builder.add_node("review", review_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "approval_gate")
    builder.add_conditional_edges("approval_gate", route_after_approval)
    builder.add_edge("execute", "review")
    builder.add_conditional_edges("review", route_after_review)
    builder.add_edge("synthesize", END)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return builder.compile(checkpointer=checkpointer)
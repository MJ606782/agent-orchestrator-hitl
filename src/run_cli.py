import uuid
from langgraph.types import Command
from src.graph import REGISTRY, build_orchestrator_graph


def run_interactive_workflow(goal: str) -> None:
    graph = build_orchestrator_graph()
    # Every workflow execution gets a unique thread_id for checkpoint tracking
    thread_config = {"configurable": {"thread_id": f"task-{uuid.uuid4().hex[:8]}"}}

    initial_state = {
        "user_goal": goal,
        "plan": None,
        "current_step_idx": 0,
        "completed_outputs": {},
        "current_output": "",
        "review_feedback": "",
        "retry_count": 0,
        "final_answer": "",
    }

    # Start graph execution
    result = graph.invoke(initial_state, config=thread_config)

    # Loop while the graph is paused at an HITL interrupt
    while "__interrupt__" in result:
        interrupt_payload = result["__interrupt__"][0].value
        print("\n" + "=" * 60)
        print("HUMAN-IN-THE-LOOP APPROVAL REQUIRED")
        print("=" * 60)
        print(f"Step {interrupt_payload['step_id']}: {interrupt_payload['title']}")
        print(f"Specialist: {interrupt_payload['specialist']}")
        print(f"Instructions: {interrupt_payload['instructions']}")
        print("=" * 60)

        choice = input("Approve this step? [y/n]: ").strip().lower()
        approved = choice in ("y", "yes")
        notes = "" if approved else input("Reason for rejection: ").strip()

        # Resume the frozen graph from SQLite checkpoint with the human's decision
        result = graph.invoke(
            Command(resume={"approved": approved, "notes": notes}),
            config=thread_config,
        )

    print("\n" + "=" * 60)
    print("FINAL WORKFLOW OUTPUT")
    print("=" * 60)
    print(result["final_answer"])
    print(f"\nTotal audited tool calls: {len(REGISTRY.audit_logs)}")


if __name__ == "__main__":
    sample_goal = (
        "Search the web for the current latest stable Python version, calculate "
        "how many days are in 3 leap years using Python, and save a final summary "
        "file named 'python_report.md' in the workspace."
    )
    run_interactive_workflow(sample_goal)
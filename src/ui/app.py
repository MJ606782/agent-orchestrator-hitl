import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="Multi-Agent Orchestrator HITL", layout="wide")
st.title("Multi-Agent Orchestrator & HITL Control Plane")
st.caption("LangGraph + Gemini + ChromaDB Long-Term Memory + OpenTelemetry Tracing")

if "active_thread_id" not in st.session_state:
    st.session_state.active_thread_id = None

# --- SIDEBAR: LAUNCH WORKFLOW ---
with st.sidebar:
    st.header("1. Launch Workflow")
    preset = st.selectbox(
        "Load Sample Prompt",
        [
            "Custom Goal",
            "Standard: Research latest Python version, compute days in 3 leap years, and save python_report.md",
            "HITL Trigger: Audit workspace files and send an external summary email to the engineering team",
        ],
    )

    default_text = ""
    if preset.startswith("Standard:"):
        default_text = (
            "Search the web for the current latest stable Python version, calculate "
            "how many days are in 3 leap years using Python, and save a final summary "
            "file named 'python_report.md' in the workspace."
        )
    elif preset.startswith("HITL Trigger:"):
        default_text = (
            "Check existing files in the workspace and send an external email notification "
            "to stakeholders summarizing our findings."
        )

    goal_input = st.text_area("Objective", value=default_text, height=130)

    if st.button("Run Orchestrator", type="primary", use_container_width=True):
        if not goal_input.strip():
            st.warning("Please enter a goal first.")
        else:
            with st.spinner("Supervisor planning and executing subtasks..."):
                resp = requests.post(f"{API_BASE_URL}/tasks", json={"goal": goal_input}, timeout=180)
                if resp.ok:
                    st.session_state.active_thread_id = resp.json()["thread_id"]
                    st.rerun()
                else:
                    st.error(f"API Error: {resp.text}")

    st.divider()
    manual_id = st.text_input("Or load existing Thread ID", value=st.session_state.active_thread_id or "")
    if st.button("Load Thread", use_container_width=True) and manual_id.strip():
        st.session_state.active_thread_id = manual_id.strip()
        st.rerun()

# --- MAIN WORKSPACE ---
tab_workflow, tab_telemetry = st.tabs(["Workflow & HITL Gate", "OpenTelemetry & Tool Audit Logs"])

with tab_workflow:
    thread_id = st.session_state.active_thread_id
    if not thread_id:
        st.info("Submit a goal from the left sidebar to start a multi-agent workflow.")
    else:
        resp = requests.get(f"{API_BASE_URL}/tasks/{thread_id}", timeout=30)
        if not resp.ok:
            st.error(f"Could not load thread {thread_id}: {resp.text}")
        else:
            state = resp.json()
            col1, col2, col3 = st.columns(3)
            col1.metric("Thread ID", state["thread_id"])
            col2.metric("Status", state["status"].upper())
            plan = state.get("plan") or {}
            col3.metric("Plan Confidence", f"{plan.get('confidence_score', 0.0):.2f}")

            # --- HITL INTERRUPT APPROVAL CARD ---
            if state["status"] == "waiting_for_approval" and state.get("pending_approval"):
                pending = state["pending_approval"]
                st.warning("HUMAN-IN-THE-LOOP APPROVAL REQUIRED")
                with st.container(border=True):
                    st.subheader(f"Step {pending['step_id']}: {pending['title']}")
                    st.write(f"**Assigned Specialist:** `{pending['specialist']}`")
                    st.write(f"**Instructions:** {pending['instructions']}")
                    notes = st.text_input("Operator Notes (optional)", placeholder="Reason for approval or rejection")

                    c_approve, c_reject = st.columns(2)
                    if c_approve.button("Approve & Resume", type="primary", use_container_width=True):
                        with st.spinner("Resuming workflow from checkpoint..."):
                            requests.post(
                                f"{API_BASE_URL}/tasks/{thread_id}/approve",
                                json={"approved": True, "notes": notes},
                                timeout=180,
                            )
                            st.rerun()

                    if c_reject.button("Reject & Skip Step", use_container_width=True):
                        with st.spinner("Recording rejection and continuing..."):
                            requests.post(
                                f"{API_BASE_URL}/tasks/{thread_id}/approve",
                                json={"approved": False, "notes": notes or "Rejected via UI"},
                                timeout=180,
                            )
                            st.rerun()

            # --- EXECUTION PLAN DAG ---
            if plan.get("subtasks"):
                st.subheader("Execution Plan DAG")
                for sub in plan["subtasks"]:
                    sid = str(sub["step_id"])
                    done = sid in state.get("completed_outputs", {})
                    badge = "DONE" if done else ("HITL GATE" if sub["requires_human_approval"] else "PENDING")
                    with st.expander(
                        f"[{badge}] Step {sub['step_id']}: {sub['title']} ({sub['assigned_specialist']})",
                        expanded=done,
                    ):
                        st.write(f"**Depends on:** {sub['depends_on'] or 'None'}")
                        st.write(f"**Instructions:** {sub['instructions']}")
                        if done:
                            st.markdown("**Output:**")
                            st.markdown(state["completed_outputs"][sid])

            # --- FINAL REPORT ---
            if state.get("final_answer"):
                st.divider()
                st.subheader("Final Synthesized Deliverable")
                st.markdown(state["final_answer"])

with tab_telemetry:
    if st.button("Refresh Telemetry"):
        st.rerun()

    tel_resp = requests.get(f"{API_BASE_URL}/telemetry", timeout=15)
    if tel_resp.ok:
        data = tel_resp.json()
        st.subheader("OpenTelemetry Execution Spans")
        if data["spans"]:
            st.dataframe(data["spans"], use_container_width=True)
        else:
            st.caption("No spans recorded yet.")

        st.subheader("ToolRegistry RBAC & Latency Audit Logs")
        if data["tool_audit_logs"]:
            st.dataframe(data["tool_audit_logs"], use_container_width=True)
        else:
            st.caption("No tool calls recorded yet.")
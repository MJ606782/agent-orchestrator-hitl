# Multi-Agent Orchestrator with Human-in-the-Loop (`agent-orchestrator-hitl`)

A stateful multi-agent orchestration engine built with **LangGraph**, **Google Gemini**, **ChromaDB**, **FastAPI**, **Streamlit**, and **OpenTelemetry**. The system decomposes complex objectives into a directed acyclic graph (DAG) of subtasks, executes them via role-restricted specialist agents, enforces automated LLM-as-a-Judge quality gates, pauses for human approval on high-risk actions, and retains cross-task lessons in long-term vector memory.

---

## System Architecture

```mermaid
flowchart TD
    User([User / Operator]) --> UI[Streamlit Control Plane]
    UI --> API[FastAPI Backend]
    API --> Graph[LangGraph StateGraph]

    subgraph Orchestration & Persistence
        Graph --> Planner[Supervisor Planner Node]
        Planner <--> Chroma[(ChromaDB Long-Term Memory)]
        Planner --> HITL{HITL Approval Gate}
        HITL -- High-Risk / Low-Confidence --> Pause([interrupt: Pause & Save to SQLite])
        Pause -- Command: resume --> Exec
        HITL -- Approved / Safe --> Exec[Specialist Executor Node]
        Exec --> Review[QA Reviewer Node]
        Review -- Rejected / Retry <= 2 --> Exec
        Review -- Passed --> Next{More Subtasks?}
        Next -- Yes --> HITL
        Next -- No --> Synth[Synthesize & Save Experience]
        Synth --> Chroma
    end

    subgraph Sandboxed Execution & Telemetry
        Exec <--> Registry[RBAC Tool Registry]
        Registry --> Tools[Web Search / Python Subprocess / Workspace I/O]
        Graph -. Spans .-> OTel[OpenTelemetry Tracer]
    end
```

---

## Core Capabilities

* **Structured DAG Planning (`src/planner.py`, `src/schemas.py`):** Uses schema-constrained decoding with Pydantic (`ExecutionPlan`, `Subtask`) to decompose user goals into dependency-ordered subtasks assigned to `researcher`, `coder`, `analyst`, or `writer` specialists.
* **RBAC Tool Registry & Sandboxing (`src/tools/registry.py`, `src/tools/builtin.py`):** Enforces per-specialist tool permissions, locks file I/O inside `workspace/` to prevent directory traversal, executes Python snippets in timeout-bounded subprocesses, and logs execution latency (`ToolCallLog`).
* **Resilient LLM Client (`src/llm.py`):** Wraps Google Gemini calls with exponential backoff and automatic model fallback across transient `429` and `503` spikes.
* **Self-Healing QA Reviewer Loop (`src/agents/reviewer.py`):** Grades every specialist output against subtask instructions using structured `ReviewResult` feedback grounded in the current date and routes failed outputs back for automated revision (up to 2 retries).
* **Durable Human-in-the-Loop Checkpoints (`src/graph.py`):** Uses LangGraph `interrupt()` backed by `SqliteSaver` (`checkpoints.db`) to freeze execution before high-risk or low-confidence actions and resume cleanly from disk via `Command(resume=...)`.
* **Dual-Layer Memory (`src/memory/long_term.py`):** Combines task-scoped working state in SQLite with persistent semantic recall in **ChromaDB**, allowing the Supervisor to retrieve past execution plans for similar goals.
* **Observability & Serving (`src/observability.py`, `src/api/main.py`, `src/ui/app.py`):** Instruments every graph node with **OpenTelemetry** spans, exposes REST endpoints via **FastAPI**, and provides a **Streamlit** operator dashboard for approvals and trace inspection.

---

## Project Structure

```text
agent-orchestrator-hitl/
├── src/
│   ├── agents/
│   │   ├── executor.py        # Bounded multi-turn ReAct tool-calling loop
│   │   └── reviewer.py        # LLM-as-a-Judge quality evaluation node
│   ├── api/
│   │   └── main.py            # FastAPI REST endpoints & checkpoint state inspection
│   ├── memory/
│   │   └── long_term.py       # ChromaDB persistent semantic experience store
│   ├── tools/
│   │   ├── builtin.py         # Sandboxed web search, Python runner, and workspace I/O
│   │   └── registry.py        # Role-based access control (RBAC) & latency audit logger
│   ├── ui/
│   │   └── app.py             # Streamlit HITL approval & telemetry dashboard
│   ├── graph.py               # LangGraph StateGraph, nodes, conditional edges, SQLite checkpointer
│   ├── llm.py                 # Gemini client with exponential backoff & model fallback
│   ├── observability.py       # OpenTelemetry tracer & in-memory span store
│   ├── planner.py             # Supervisor DAG task-decomposition agent
│   ├── run_cli.py             # Interactive terminal runner with HITL prompt support
│   └── schemas.py             # Shared Pydantic data contracts
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Local Setup (Python 3.11+)

```bash
git clone [https://github.com/MJ606782/agent-orchestrator-hitl.git](https://github.com/MJ606782/agent-orchestrator-hitl.git)
cd agent-orchestrator-hitl

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your Google Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
MODEL_NAME=gemini-3.5-flash-lite
```

### 3. Run via Interactive CLI

```bash
python -m src.run_cli
```

### 4. Run FastAPI Backend + Streamlit Dashboard

Open two terminals with `venv` activated:

```bash
# Terminal 1: Start FastAPI server (Swagger UI available at http://localhost:8000/docs)
uvicorn src.api.main:app --reload --port 8000

# Terminal 2: Start Streamlit Control Plane (opens at http://localhost:8501)
streamlit run src/ui/app.py
```

### 5. Run with Docker Compose

```bash
docker compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/tasks` | Start a new multi-agent workflow (`{"goal": "..."}`) |
| `GET` | `/tasks/{thread_id}` | Fetch live DAG progress, outputs, or pending HITL approval payload |
| `POST` | `/tasks/{thread_id}/approve` | Resume a paused workflow (`{"approved": true, "notes": "..."}`) |
| `GET` | `/telemetry` | Retrieve OpenTelemetry node spans and `ToolRegistry` audit logs |

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

import subprocess
import sys
from pathlib import Path
from ddgs import DDGS

# All file operations are locked inside this folder
WORKSPACE_DIR = Path("workspace").resolve()
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_safe_path(filename: str) -> Path:
    """Prevents directory traversal attacks like '../../.env'."""
    target_path = (WORKSPACE_DIR / filename).resolve()
    if not str(target_path).startswith(str(WORKSPACE_DIR)):
        raise ValueError(f"Access denied: '{filename}' escapes the workspace directory.")
    return target_path


def web_search(query: str, max_results: int = 3) -> str:
    """Search the web for up-to-date facts, documentation, or benchmarks.

    Args:
        query: Specific search query string.
        max_results: Number of search results to return (1 to 5).
    """
    max_results = max(1, min(max_results, 5))
    results = DDGS().text(query, max_results=max_results)
    if not results:
        return "No search results found."

    formatted = []
    for i, item in enumerate(results, 1):
        formatted.append(
            f"[{i}] {item.get('title', 'No Title')}\n"
            f"URL: {item.get('href', '')}\n"
            f"Snippet: {item.get('body', '')}"
        )
    return "\n\n".join(formatted)


def write_workspace_file(filename: str, content: str) -> str:
    """Write text or code to a file inside the safe workspace directory.

    Args:
        filename: Relative file name (e.g., 'report.md' or 'benchmark.py').
        content: Full text content to save into the file.
    """
    safe_path = _resolve_safe_path(filename)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    safe_path.write_text(content, encoding="utf-8")
    return f"Successfully wrote {len(content)} characters to workspace/{filename}"


def read_workspace_file(filename: str) -> str:
    """Read the contents of an existing file inside the safe workspace directory.

    Args:
        filename: Relative file name inside workspace/.
    """
    safe_path = _resolve_safe_path(filename)
    if not safe_path.exists():
        raise FileNotFoundError(f"File 'workspace/{filename}' does not exist.")
    return safe_path.read_text(encoding="utf-8")


def run_python_code(code: str) -> str:
    """Execute a short Python snippet in a separate subprocess with a 10-second timeout.

    Args:
        code: Valid Python code to execute. Use print() to output results.
    """
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=10,
        cwd=str(WORKSPACE_DIR),
    )
    output = ""
    if result.stdout:
        output += f"STDOUT:\n{result.stdout}"
    if result.stderr:
        output += f"\nSTDERR:\n{result.stderr}"
    return output.strip() or "Code executed successfully with no printed output."
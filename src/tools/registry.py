import time
from typing import Callable
from src.schemas import ToolCallLog
from src.tools.builtin import (
    read_workspace_file,
    run_python_code,
    web_search,
    write_workspace_file,
)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Callable] = {}
        self._permissions: dict[str, set[str]] = {}
        self.audit_logs: list[ToolCallLog] = []

    def register(self, func: Callable, allowed_specialists: list[str]) -> None:
        """Register a Python function and define which specialist roles may call it."""
        self._tools[func.__name__] = func
        self._permissions[func.__name__] = set(allowed_specialists)

    def get_tools_for_specialist(self, specialist: str) -> list[Callable]:
        """Return only the callable tools permitted for a given specialist role."""
        return [
            func
            for name, func in self._tools.items()
            if specialist in self._permissions.get(name, set())
        ]

    def execute(self, tool_name: str, specialist: str, args: dict) -> str:
        """Validate permissions, execute the tool safely, and log latency/output."""
        start = time.perf_counter()

        if tool_name not in self._tools:
            output = f"Error: Tool '{tool_name}' is not registered."
            success = False
        elif specialist not in self._permissions.get(tool_name, set()):
            output = f"PermissionError: Specialist '{specialist}' cannot use '{tool_name}'."
            success = False
        else:
            try:
                raw_result = self._tools[tool_name](**args)
                output = str(raw_result)
                success = True
            except Exception as exc:
                # Return error text so the LLM can adjust its parameters and retry
                output = f"{type(exc).__name__}: {exc}"
                success = False

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        self.audit_logs.append(
            ToolCallLog(
                tool_name=tool_name,
                specialist=specialist,
                arguments=args,
                output=output[:500],  # Truncate huge outputs in logs
                success=success,
                latency_ms=latency_ms,
            )
        )
        return output


def build_default_registry() -> ToolRegistry:
    """Factory creating the standard registry with role-based tool bindings."""
    registry = ToolRegistry()
    registry.register(web_search, allowed_specialists=["researcher", "analyst"])
    registry.register(run_python_code, allowed_specialists=["coder", "analyst"])
    registry.register(
        write_workspace_file, allowed_specialists=["coder", "writer", "analyst"]
    )
    registry.register(
        read_workspace_file,
        allowed_specialists=["researcher", "coder", "analyst", "writer"],
    )
    return registry
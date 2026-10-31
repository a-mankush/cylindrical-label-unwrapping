"""The pipeline's two outcomes besides success: warnings returned as data, and one error type.

Nothing inside the pipeline prints or logs. Each module returns its warnings, the
entry point collects them, and the CLI decides where they go.
"""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Warning:  # noqa: A001 - the domain's name; it never leaves the package as the builtin's stand-in
    """An implausible estimate for which a fallback exists. The run continues."""

    stage: str
    message: str
    value: Any = None

    def __str__(self) -> str:
        value = "" if self.value is None else f" (value: {_fmt(self.value)})"
        return f"[{self.stage}] {self.message}{value}"


class PipelineError(Exception):
    """No meaningful output can be produced. Names the stage, the view (1-based, or None) and the measured value."""

    def __init__(self, stage: str, view: int | None, value: Any, message: str):
        self.stage, self.view, self.value, self.message = stage, view, value, message
        where = f"view {view}" if view is not None else "all views"
        super().__init__(f"[{stage}] {where}: {message} (value: {_fmt(value)})")


def _fmt(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)

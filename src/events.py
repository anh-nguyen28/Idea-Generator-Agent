from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Any, Literal

EventKind = Literal[
    "run_started",
    "phase_started",
    "phase_ended",
    "agent_started",
    "agent_chunk",
    "agent_completed",
    "handoff",
    "warning",
    "error",
    "run_completed",
]


@dataclass
class WorkflowEvent:
    kind: EventKind
    message: str
    phase: str | None = None
    agent: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time)


def append_event(events: list[WorkflowEvent], **kwargs) -> None:
    events.append(WorkflowEvent(**kwargs))

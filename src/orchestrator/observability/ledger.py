"""
RunLedger — step-level execution snapshots for agent observability.

Records an immutable StepSnapshot after every LLM turn, capturing the message
state before the call, the decision produced, tool calls made, token usage, and
a pointer to the corresponding Langfuse span. The RunLedger accumulates these
snapshots and supports replaying from any step for forking and time-travel.

Usage::

    from orchestrator.observability import RunLedger
    from orchestrator.agent.utils.context_utils import create_run_context

    ledger = RunLedger(run_id="run-001", query=user_input)
    ctx = create_run_context(...)
    ctx.ledger = ledger

    response = await runner.run(agent, user_input, context=ctx)

    for snap in ledger.snapshots:
        print(snap.index, snap.agent_name, snap.output[:80])

    # Replay from step 1 to fork execution
    forked_messages = ledger.replay_from(1)
    response2 = await runner.run(agent, forked_messages, context=new_ctx)
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StepSnapshot(BaseModel):
    """Immutable record of one agent turn."""

    model_config = ConfigDict(frozen=True)

    index: int
    agent_name: str
    input_messages: list[dict[str, Any]]
    output: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str | None = None
    latency_ms: float = 0.0
    trace_id: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RunLedger(BaseModel):
    """Ordered, append-only collection of StepSnapshots for one agent run."""

    run_id: str
    query: str = ""
    snapshots: list[StepSnapshot] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def append(self, snapshot: StepSnapshot) -> None:
        """Append an immutable snapshot to the ledger."""
        self.snapshots.append(snapshot)

    def replay_from(self, index: int) -> list[dict[str, Any]]:
        """Return the message state captured at step `index`.

        Pass the result directly to runner.run() as the input to fork execution
        from that point forward.
        """
        if not self.snapshots or index >= len(self.snapshots):
            return []
        return list(self.snapshots[index].input_messages)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

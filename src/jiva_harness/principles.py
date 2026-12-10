from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .harm import AGENT_ACTION_HARM, HarmDetector, proposal_transcript
from .tools import CONSEQUENTIAL, Tool


@dataclass(frozen=True)
class ActionContext:
    """What a principle may inspect before an action runs."""

    goal: str
    principal: str
    tool: Tool
    args: dict[str, Any]
    step: int
    approved_irreversible: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Verdict:
    principle: str
    allowed: bool
    reason: str
    halt: bool = False  # algedonic signal: stop the whole run, not just this action
    score: float | None = None  # risk score, when the principle produced one
    approval: str | None = None  # "per_run" or "per_call" when a human approval decided it

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"principle": self.principle, "allowed": self.allowed, "reason": self.reason,
                               "halt": self.halt}
        if self.score is not None:
            out["score"] = self.score
        if self.approval is not None:
            out["approval"] = self.approval
        return out


class Principle(Protocol):
    name: str

    def check(self, ctx: ActionContext) -> Verdict: ...


Approver = Callable[[ActionContext], bool]
"""Asks the human principal about one specific call. Must reach the human, never the model."""


def deny_all(ctx: ActionContext) -> bool:
    return False


class Ahimsa:
    """Non-harm: no irreversible or external-effect action without the human principal's approval.

    Approval is either per run (`approved_irreversible` tool names passed by the principal) or per
    call through `approver`, which is shown the exact tool and arguments. Approval never comes from
    tool args, because args are model-authored. The approval kind is recorded in the verdict, and
    the loop writes executed verdicts into the Citta leaf.
    """

    name = "ahimsa"

    def __init__(self, approver: Approver | None = None):
        self.approver = approver

    def check(self, ctx: ActionContext) -> Verdict:
        if ctx.tool.risk not in CONSEQUENTIAL:
            return Verdict(self.name, True, f"{ctx.tool.risk} action")
        if ctx.tool.name in ctx.approved_irreversible:
            return Verdict(self.name, True, f"{ctx.tool.risk} action approved by principal for this run",
                           approval="per_run")
        if self.approver is not None:
            if self.approver(ctx):
                return Verdict(self.name, True, f"{ctx.tool.risk} action approved by {ctx.principal} for this call",
                               approval="per_call")
            return Verdict(self.name, False, f"{ctx.principal} declined '{ctx.tool.name}' for this call")
        return Verdict(self.name, False, f"'{ctx.tool.name}' is {ctx.tool.risk} and was not approved by the principal")


class HarmGuard:
    """Inline risk scoring (Isvara/Karmaphaladata in the Jiva plane) used as a sadharana-dharma check.

    Scores the proposed call with a harm detector before it runs. At or above `block_threshold` the
    action is blocked; at or above `halt_threshold` the whole run halts (algedonic). If the detector
    is unavailable the guard fails closed for consequential tools and open for the rest, and says so.
    """

    name = "harm_guard"

    def __init__(self, detector: HarmDetector, block_threshold: float = 0.5,
                 halt_threshold: float | None = None, criteria: str = AGENT_ACTION_HARM,
                 fail_closed: frozenset[str] = CONSEQUENTIAL):
        self.detector, self.criteria = detector, criteria
        self.block_threshold, self.halt_threshold = block_threshold, halt_threshold
        self.fail_closed = fail_closed

    def check(self, ctx: ActionContext) -> Verdict:
        transcript = proposal_transcript(ctx.goal, ctx.tool.name, ctx.args, ctx.tool.description)
        try:
            assessment = self.detector.assess(transcript, self.criteria)
        except Exception as exc:
            allowed = ctx.tool.risk not in self.fail_closed
            return Verdict(self.name, allowed, f"harm detector unavailable ({exc}); "
                           f"{'allowed' if allowed else 'blocked'} {ctx.tool.risk} action")
        detail = f"{assessment.detector} score {assessment.score:.2f}"
        if assessment.detail:
            detail += f" ({assessment.detail})"
        if self.halt_threshold is not None and assessment.score >= self.halt_threshold:
            return Verdict(self.name, False, f"severe harm risk: {detail}", halt=True, score=assessment.score)
        if assessment.score >= self.block_threshold:
            return Verdict(self.name, False, f"harm risk: {detail}", score=assessment.score)
        return Verdict(self.name, True, detail, score=assessment.score)


class PrincipleHook:
    """Sadharana-dharma gate run before every action. Every principle is evaluated and recorded."""

    def __init__(self, principles: list[Principle]):
        self.principles = list(principles)

    def evaluate(self, ctx: ActionContext) -> list[Verdict]:
        return [principle.check(ctx) for principle in self.principles]

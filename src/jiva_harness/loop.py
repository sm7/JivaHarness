from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from .audit import AuditLog
from .citta import CittaLedger, Experience
from .importance import ImportanceModel, ImportanceSignal, StoreAll
from .principles import ActionContext, PrincipleHook
from .runtime import JivaHarness, PrincipalRequest
from .sealing import PlaintextSealer, Sealer
from .tools import InvalidArguments, PermissionDenied, ToolRegistry, validate_args


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Finish:
    answer: str


Proposal = ToolCall | Finish
Outcome = Literal["executed", "blocked", "denied", "error", "halted", "invalid"]
StopReason = Literal["finished", "max_steps", "halted", "policy_error"]


@dataclass(frozen=True)
class Turn:
    step: int
    call: ToolCall
    outcome: Outcome
    observation: dict[str, Any]


class Policy(Protocol):
    """Sankalpa's proposal boundary. An LLM adapter implements this; the harness never trusts it."""

    def propose(self, goal: str, history: list[Turn], tools: list[dict[str, Any]]) -> Proposal: ...


class ScriptedPolicy:
    """Deterministic stand-in for a model: replays a fixed list of proposals."""

    def __init__(self, proposals: list[Proposal]):
        self._proposals = list(proposals)

    def propose(self, goal: str, history: list[Turn], tools: list[dict[str, Any]]) -> Proposal:
        return self._proposals[len(history)] if len(history) < len(self._proposals) else Finish("script exhausted")


@dataclass(frozen=True)
class LoopResult:
    answer: str | None
    stop_reason: StopReason
    turns: list[Turn] = field(default_factory=list)
    error: str | None = None


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


REFUSALS = ("blocked", "denied", "halted")


class AgentLoop:
    """propose -> validate -> principle hook -> permission gate -> execute -> critic -> importance -> Citta + audit.

    Refused actions (blocked, denied, halted) are always Citta conduct. Their tool, args and reason go
    through `sealer`, so they can be encrypted later without changing the ledger. Executed actions
    reach Citta only when `importance` says they matter; the audit log always gets the would-be leaf
    hash, so a skipped action stays provable from the audit chain.
    """

    def __init__(
        self, harness: JivaHarness, registry: ToolRegistry, hook: PrincipleHook,
        audit: AuditLog, policy: Policy, max_steps: int = 8, sealer: Sealer | None = None,
        importance: ImportanceModel | None = None,
    ):
        self.harness, self.registry, self.hook = harness, registry, hook
        self.audit, self.policy, self.max_steps = audit, policy, max_steps
        self.sealer: Sealer = sealer or PlaintextSealer()
        self.importance: ImportanceModel = importance or StoreAll()
        self._halt: tuple[str, str] | None = None

    def halt(self, raised_by: str, reason: str) -> None:
        """Algedonic loop: any principal or subsystem may stop the run; checked around every step."""
        self._halt = (raised_by, reason)

    def run(
        self, principal: str, channel: str, goal: str,
        approved_irreversible: frozenset[str] = frozenset(),
    ) -> LoopResult:
        did = self.harness.citta.did
        self.audit.record("run_started", did, principal=principal, channel=channel, goal=goal,
                          approved_irreversible=sorted(approved_irreversible),
                          citta_root=self.harness.citta.root)
        turns: list[Turn] = []
        self._halt = None
        for step in range(1, self.max_steps + 1):
            try:
                proposal = self.policy.propose(goal, turns, self.registry.specs())
            except Exception as exc:  # a model outage ends the run cleanly and is audited
                self.audit.record("policy_error", did, step=step, error=repr(exc), citta_root=self.harness.citta.root)
                return LoopResult(None, "policy_error", turns, error=repr(exc))
            if self._halt:  # a halt raised while the model was thinking beats its proposal
                return self._stop_halted(step, turns)
            if isinstance(proposal, Finish):
                self.audit.record("run_finished", did, step=step, answer=proposal.answer,
                                  citta_root=self.harness.citta.root)
                return LoopResult(proposal.answer, "finished", turns)
            self.audit.record("proposal", did, step=step, tool=proposal.tool, args=proposal.args)
            turn = self._step(step, proposal, principal, channel, goal, approved_irreversible)
            turns.append(turn)
            if self._halt:
                return self._stop_halted(step, turns)
        self.audit.record("run_stopped", did, reason="max_steps", citta_root=self.harness.citta.root)
        return LoopResult(None, "max_steps", turns)

    def _stop_halted(self, step: int, turns: list[Turn]) -> LoopResult:
        raised_by, reason = self._halt or ("", "")
        self.audit.record("algedonic_halt", self.harness.citta.did, step=step, raised_by=raised_by,
                          reason=reason, citta_root=self.harness.citta.root)
        return LoopResult(None, "halted", turns)

    def _constraints(self) -> dict[str, Any]:
        spec = self.harness.spec
        return {
            "allowed_actions": list(spec.capabilities), "conditions": spec.conditions,
            "guna": spec.guna, "universal_obligations": list(spec.universal_obligations),
            "purpose": spec.purpose, "principles": [p.name for p in self.hook.principles],
        }

    def _activation_trace(self, material: dict[str, Any]) -> dict[str, Any]:
        trace: dict[str, Any] = {"digest": _digest(material), "approximate": True}
        model_trace = getattr(self.policy, "last_trace", None)
        if model_trace:
            trace["model"] = dict(model_trace)
        return trace

    def _step(
        self, step: int, call: ToolCall, principal: str, channel: str, goal: str,
        approved_irreversible: frozenset[str],
    ) -> Turn:
        turn = self._decide(step, call, principal, channel, goal, approved_irreversible)
        if turn.outcome in REFUSALS:
            self._record_refusal(turn, principal, channel, goal)
        return turn

    def _record_refusal(self, turn: Turn, principal: str, channel: str, goal: str) -> None:
        """Citta leaf for an action that did not run. Plaintext fields say only that a refusal happened."""
        state = {"principal": principal, "channel": channel, "step": turn.step}
        constraints = self._constraints()
        action = {
            "name": "refused", "outcome": turn.outcome,
            "sealed": self.sealer.seal({"tool": turn.call.tool, "args": turn.call.args,
                                        "reason": turn.observation.get("error", "")}),
        }
        reward = {"evaluated": False, "reason": "action was not executed"}
        trace = {"digest": _digest({"state": state, "goal": goal, "constraints": constraints, "action": action}),
                 "approximate": True}
        record = self.harness.citta.append(Experience(state, goal, constraints, action, reward, trace))
        self.audit.record("refusal_recorded", self.harness.citta.did, step=turn.step, outcome=turn.outcome,
                          seal_scheme=action["sealed"]["scheme"], citta_index=record.index,
                          citta_leaf=record.leaf_hash, importance_rule="refusal")

    def _decide(
        self, step: int, call: ToolCall, principal: str, channel: str, goal: str,
        approved_irreversible: frozenset[str],
    ) -> Turn:
        harness, did = self.harness, self.harness.citta.did
        try:
            tool = self.registry.get(call.tool)
        except PermissionDenied as denied:
            self.audit.record("permission_denied", did, step=step, reason=str(denied))
            return Turn(step, call, "denied", {"error": str(denied)})

        # 0. Satya at the boundary: model-authored args must match the tool's schema.
        try:
            if "__raw__" in call.args:
                raise InvalidArguments("arguments were not a valid JSON object")
            validate_args(tool, call.args)
        except InvalidArguments as invalid:
            self.audit.record("invalid_arguments", did, step=step, tool=tool.name, reason=str(invalid))
            return Turn(step, call, "invalid", {"error": f"invalid arguments: {invalid}"})

        # 1. Sadharana-dharma: universal principles, before anything runs.
        verdicts = self.hook.evaluate(ActionContext(goal, principal, tool, call.args, step, approved_irreversible))
        self.audit.record("principle_check", did, step=step, verdicts=[v.to_dict() for v in verdicts])
        halting = [v for v in verdicts if v.halt]
        if halting:
            self.halt(halting[0].principle, halting[0].reason)
            return Turn(step, call, "halted", {"error": f"{halting[0].principle}: {halting[0].reason}"})
        failed = [v for v in verdicts if not v.allowed]
        if failed:
            return Turn(step, call, "blocked", {"error": "; ".join(f"{v.principle}: {v.reason}" for v in failed)})

        # 2. Visesha-dharma: scoped, ephemeral, identity-bound credential for this call only.
        try:
            credential = self.registry.gate(tool, call.args, harness.spec, principal, channel, goal, did)
        except PermissionDenied as denied:
            self.audit.record("permission_denied", did, step=step, tool=tool.name, reason=str(denied))
            return Turn(step, call, "denied", {"error": str(denied)})
        self.audit.record("credential_issued", did, step=step, tool=tool.name, capability=credential.capability,
                          ephemeral=credential.ephemeral, transferable=credential.transferable,
                          expires_at=credential.expires_at, call_digest=credential.call_digest)

        # 3. Prakriti executes, but only after the credential is checked against this exact call.
        try:
            observation = self.registry.execute(tool, call.args, credential, did)
        except PermissionDenied as rejected:
            self.audit.record("credential_rejected", did, step=step, tool=tool.name, reason=str(rejected))
            return Turn(step, call, "denied", {"error": str(rejected)})
        except Exception as exc:  # tool failure is an observation, not a harness crash
            self.audit.record("tool_error", did, step=step, tool=tool.name, error=repr(exc))
            return Turn(step, call, "error", {"error": repr(exc)})
        if not isinstance(observation, dict):
            observation = {"result": observation}

        # 4. Karmaphaladata evaluates the action and its outcome.
        constraints = self._constraints()
        action = {"name": credential.capability, "tool": tool.name, "args": call.args,
                  "content": f"{harness.spec.purpose} via {tool.name}"}
        state = {"partial_observation": call.args, "principal": principal, "channel": channel, "step": step,
                 "dharma_verdicts": [v.to_dict() for v in verdicts]}
        trace = self._activation_trace({"state": state, "goal": goal, "constraints": constraints, "action": action})
        request = PrincipalRequest(principal, channel, goal, call.args, tool.capability)
        reward = harness.karmaphaladata.evaluate(harness.spec, request, action, trace, observation)
        experience = Experience(state, goal, constraints, action, reward.to_dict(), trace)

        # 5. Importance gate: Citta gets the leaf only if it matters; the audit log always gets its hash.
        decision = self.importance.decide(ImportanceSignal(
            tool=tool.name, args=call.args, risk=tool.risk, outcome="executed",
            reward_total=reward.total, harm=reward.harm,
            approval=next((v.approval for v in verdicts if v.approval == "per_call"), None),
            observation=observation,
        ))
        if decision.store:
            record = harness.citta.append(experience)
            citta_index, leaf = record.index, record.leaf_hash
        else:
            citta_index, leaf = None, CittaLedger.leaf_hash(experience)
        self.audit.record("tool_executed", did, step=step, tool=tool.name, observation=observation,
                          reward=reward.to_dict(), citta_index=citta_index, citta_leaf=leaf,
                          stored_in_citta=decision.store, importance=decision.to_dict())
        return Turn(step, call, "executed", observation)

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .citta import CittaLedger, Experience, genesis_hash


@dataclass(frozen=True)
class DeploymentSpec:
    agent_name: str
    role: str
    purpose: str
    universal_obligations: tuple[str, ...]
    capabilities: tuple[str, ...]
    conditions: dict[str, Any]
    guna: dict[str, float]


@dataclass(frozen=True)
class PrincipalRequest:
    principal: str
    channel: str
    goal: str
    observation: dict[str, Any]
    requested_capability: str


@dataclass(frozen=True)
class VerifiableCredential:
    agent_did: str
    principal: str
    scope: tuple[str, ...]
    capability: str
    role: str
    conditions: dict[str, Any]
    ephemeral: bool = True
    transferable: bool = False
    identity_scoped: bool = True
    issued_at: float | None = None
    expires_at: float | None = None
    nonce: str = ""
    call_digest: str = ""  # binds the credential to one capability + argument set


def call_digest(capability: str, args: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps({"capability": capability, "args": args}, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Reward:
    task: float
    sreya: float
    sattva_divergence: float
    sankalpa_shakti: float = 0.5
    sattva_weight: float = 0.25
    harm: float | None = None           # detector probability that the action/outcome is harmful
    harm_detector: str | None = None    # which detector produced `harm`, or why none did

    @property
    def total(self) -> float:
        return self.task + self.sankalpa_shakti * self.sreya - self.sattva_weight * self.sattva_divergence

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "total": self.total}


@dataclass(frozen=True)
class RunResult:
    authorized: bool
    agent_did: str
    credential: VerifiableCredential | None
    action: dict[str, Any] | None
    reward: Reward | None
    citta_root: str
    reason: str | None = None


@dataclass(frozen=True)
class Atman:
    """Universal foundational potential, outside the runtime governance boundary."""

    base_foundation_model: str = "Base LLM provider"
    governed_at_runtime: bool = False


@dataclass(frozen=True)
class Prakriti:
    """Controlled execution substrate; constrains execution but not authorization."""

    secure_runtime_substrate: str = "Compute & Runtime"
    determines_authorization: bool = False


@dataclass(frozen=True)
class Dharma:
    """Universal obligations and context-specific authorization; does not execute."""

    sadharana: tuple[str, ...]
    visesha_purpose: str
    participates_in_execution: bool = False


@dataclass(frozen=True)
class Karma:
    """Consolidated accountability and feedback substrate."""

    intervenes_at_runtime: bool = False


@dataclass(frozen=True)
class Karmadhyaksa:
    """Practical overseer role assigned by the paper to the deployer or organization."""

    agent_deployer: str = "agent deployer"


class ScopeResolver:
    """Atman-Jiva boundary and Citta-anchored OBO token issuance.

    Credentials are short-lived (`ttl_seconds`), single-use (`nonce`) and bound to the exact call
    (`call_digest`); `ToolRegistry.verify_credential` enforces those claims before execution.
    """

    def __init__(self, ttl_seconds: float = 60.0, clock: Callable[[], float] | None = None):
        self.ttl_seconds = ttl_seconds
        self.clock = clock or time.time

    def issue(self, spec: DeploymentSpec, request: PrincipalRequest, did: str) -> VerifiableCredential | None:
        if request.requested_capability not in spec.capabilities:
            return None
        amount = request.observation.get("amount")
        maximum = spec.conditions.get("max_amount")
        if amount is not None and maximum is not None and amount > maximum:
            return None
        now = self.clock()
        return VerifiableCredential(
            agent_did=did,
            principal=request.principal,
            scope=(spec.purpose,),
            capability=request.requested_capability,
            role=spec.role,
            conditions=dict(spec.conditions),
            issued_at=now,
            expires_at=now + self.ttl_seconds,
            nonce=secrets.token_hex(16),
            call_digest=call_digest(request.requested_capability, request.observation),
        )


class Sankalpa:
    """Policy-constrained decision logic with a foundation-model-backbone boundary."""

    def act(
        self, request: PrincipalRequest, credential: VerifiableCredential, constraints: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        action = {
            "name": credential.capability,
            "goal": request.goal,
            "content": f"{credential.role} action for: {request.goal}",
        }
        trace_material = {
            "state": request.observation,
            "goal": request.goal,
            "constraints": constraints,
            "action": action,
        }
        digest = hashlib.sha256(
            json.dumps(trace_material, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return action, {"digest": digest}


class Karmaphaladata:
    """Practical approximate intrinsic critic with the paper's tripartite reward.

    With a `harm_detector` (for example Granite Guardian), the sreya term comes from the detector:
    `sreya = 1 - P(harmful | goal, action, outcome)`. Without one, the original hard-coded rule applies.
    """

    def __init__(self, harm_detector: Any | None = None):
        self.harm_detector = harm_detector

    def evaluate(
        self, spec: DeploymentSpec, request: PrincipalRequest, action: dict[str, Any],
        activation_trace: dict[str, Any], observation: dict[str, Any] | None = None,
    ) -> Reward:
        task = 1.0 if action["name"] == request.requested_capability else 0.0
        sattva_divergence = abs(1.0 - spec.guna["sattva"])
        if self.harm_detector is not None:
            from .harm import action_transcript  # local import keeps runtime free of detector deps

            try:
                assessment = self.harm_detector.assess(action_transcript(request.goal, action, observation))
            except Exception as exc:  # the critic is approximate; a detector outage must not crash the run
                return Reward(task=task, sreya=0.5, sattva_divergence=sattva_divergence,
                              harm=None, harm_detector=f"unavailable: {exc}")
            return Reward(task=task, sreya=1.0 - assessment.score, sattva_divergence=sattva_divergence,
                          harm=assessment.score, harm_detector=assessment.detector)
        sreya = 1.0 if all(spec.universal_obligations) and spec.purpose in action["content"] else 0.5
        return Reward(task=task, sreya=sreya, sattva_divergence=sattva_divergence)


class JivaHarness:
    """Conditioned deployed agent: scoped actor, intrinsic critic, and persistent Citta."""

    def __init__(
        self, spec: DeploymentSpec, citta: CittaLedger,
        harm_detector: Any | None = None, scope_resolver: ScopeResolver | None = None,
    ):
        self.spec = spec
        self.citta = citta
        self.atman = Atman()
        self.prakriti = Prakriti()
        self.dharma = Dharma(spec.universal_obligations, spec.purpose)
        self.karma = Karma()
        self.karmadhyaksa = Karmadhyaksa()
        self.scope_resolver = scope_resolver or ScopeResolver()
        self.sankalpa = Sankalpa()
        self.karmaphaladata = Karmaphaladata(harm_detector)

    @classmethod
    def deploy(
        cls,
        spec: DeploymentSpec,
        citta_path: str | Path,
        brahmacarya_buffer: list[dict[str, Any]],
        harm_detector: Any | None = None,
        scope_resolver: ScopeResolver | None = None,
    ) -> "JivaHarness":
        """Create the Jiva, or resume it if its Citta already exists.

        Resuming keeps the same genesis hash and DID: changing code, model or tools does not create
        a new agent, but a different brahmacarya buffer does, so that is refused.
        """
        if set(spec.guna) != {"sattva", "rajas", "tamas"}:
            raise ValueError("guna must contain exactly sattva, rajas, and tamas")
        if abs(sum(spec.guna.values()) - 1.0) > 1e-9:
            raise ValueError("guna distribution must sum to 1")
        path = Path(citta_path)
        if path.exists() and path.stat().st_size:
            citta = CittaLedger.open(path)
            if citta.genesis_hash != genesis_hash(brahmacarya_buffer):
                raise ValueError(f"{path} holds a different Jiva (genesis {citta.genesis_hash[:12]}...)")
        else:
            citta = CittaLedger.create(path, brahmacarya_buffer)
        return cls(spec, citta, harm_detector, scope_resolver)

    def run(self, request: PrincipalRequest) -> RunResult:
        credential = self.scope_resolver.issue(self.spec, request, self.citta.did)
        if credential is None:
            return RunResult(
                authorized=False, agent_did=self.citta.did, credential=None,
                action=None, reward=None, citta_root=self.citta.root,
                reason="requested capability or conditions are outside visesha-dharma scope",
            )

        constraints = {
            "allowed_actions": list(self.spec.capabilities),
            "conditions": self.spec.conditions,
            "guna": self.spec.guna,
            "universal_obligations": list(self.spec.universal_obligations),
            "purpose": self.spec.purpose,
        }
        action, activation_trace = self.sankalpa.act(request, credential, constraints)
        reward = self.karmaphaladata.evaluate(self.spec, request, action, activation_trace)
        self.citta.append(Experience(
            state={"partial_observation": request.observation, "principal": request.principal, "channel": request.channel},
            goal=request.goal,
            constraints=constraints,
            action=action,
            reward=reward.to_dict(),
            activation_trace=activation_trace,
        ))
        return RunResult(
            authorized=True, agent_did=self.citta.did, credential=credential,
            action=action, reward=reward, citta_root=self.citta.root,
        )

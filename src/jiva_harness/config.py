"""Load a deployment file and assemble a governed AgentLoop from it.

A deployment file is the Karmadhyaksa's (deployer's) declaration of one Jiva: its viśeṣa-dharma
(role, purpose, capabilities, conditions), guṇa distribution, brahmacarya buffer (identity), the
Prakṛti tools it may touch, and which detector and importance model govern it. See
`deployments/procurement.json`.
"""
from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import AuditLog
from .harm import GraniteGuardian, HarmDetector, KeywordHarmDetector
from .importance import ImportanceModel, LogisticImportanceModel, StoreAll
from .loop import AgentLoop, Policy
from .principles import Ahimsa, Approver, HarmGuard, Principle, PrincipleHook
from .runtime import DeploymentSpec, JivaHarness, ScopeResolver
from .tools import Tool, ToolRegistry


@dataclass(frozen=True)
class Deployment:
    spec: DeploymentSpec
    brahmacarya_buffer: list[dict[str, Any]]
    tools: tuple[str, ...]
    harm_detector: dict[str, Any] | None
    importance: dict[str, Any] | str
    max_steps: int = 8
    credential_ttl_seconds: float = 60.0

    @classmethod
    def load(cls, path: str | Path) -> "Deployment":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        spec = DeploymentSpec(
            agent_name=data["agent_name"], role=data["role"], purpose=data["purpose"],
            universal_obligations=tuple(data["universal_obligations"]),
            capabilities=tuple(data["capabilities"]), conditions=dict(data.get("conditions", {})),
            guna=dict(data["guna"]),
        )
        return cls(
            spec=spec, brahmacarya_buffer=list(data["brahmacarya_buffer"]), tools=tuple(data["tools"]),
            harm_detector=data.get("harm_detector"), importance=data.get("importance", "store_all"),
            max_steps=int(data.get("max_steps", 8)),
            credential_ttl_seconds=float(data.get("credential_ttl_seconds", 60.0)),
        )


def load_tool(reference: str) -> Tool:
    """'package.module:attribute' -> Tool."""
    module_name, _, attribute = reference.partition(":")
    if not attribute:
        raise ValueError(f"tool reference must look like 'module:attribute', got {reference!r}")
    tool = getattr(importlib.import_module(module_name), attribute)
    if not isinstance(tool, Tool):
        raise TypeError(f"{reference} is not a Tool")
    return tool


def build_detector(config: dict[str, Any] | None) -> HarmDetector | None:
    if not config:
        return None
    kind = config.get("kind")
    if kind == "granite-guardian":
        base_url = os.environ.get("JIVA_GUARDIAN_URL", config.get("base_url", ""))
        if not base_url:
            raise ValueError("granite-guardian needs base_url (or JIVA_GUARDIAN_URL)")
        return GraniteGuardian(
            base_url=base_url, model=os.environ.get("JIVA_GUARDIAN_MODEL", config.get("model", "ibm-granite/granite-guardian-4.1-8b")),
            api_key=os.environ.get(config.get("api_key_env", "JIVA_GUARDIAN_API_KEY")),
            threshold=float(config.get("block_threshold", 0.5)), think=bool(config.get("think", False)),
        )
    if kind == "keyword":
        return KeywordHarmDetector(threshold=float(config.get("block_threshold", 0.5)))
    raise ValueError(f"unknown harm_detector kind: {kind!r}")


def build_importance(config: dict[str, Any] | str) -> ImportanceModel:
    if config == "store_all":
        return StoreAll()
    if isinstance(config, dict):
        return LogisticImportanceModel(weights=config.get("weights"), bias=float(config.get("bias", -2.0)),
                                       threshold=float(config.get("threshold", 0.5)))
    raise ValueError(f"unknown importance config: {config!r}")


def build_loop(
    deployment: Deployment, state_dir: str | Path, policy: Policy,
    approver: Approver | None = None, detector: HarmDetector | None = None,
) -> AgentLoop:
    """Deploy or resume the Jiva in `state_dir` and wire the governed loop around `policy`."""
    state_dir = Path(state_dir)
    detector = detector if detector is not None else build_detector(deployment.harm_detector)
    harness = JivaHarness.deploy(
        deployment.spec, state_dir / "citta.jsonl", deployment.brahmacarya_buffer,
        harm_detector=detector, scope_resolver=ScopeResolver(ttl_seconds=deployment.credential_ttl_seconds),
    )
    registry = ToolRegistry(harness.scope_resolver)
    for reference in deployment.tools:
        registry.register(load_tool(reference))
    principles: list[Principle] = [Ahimsa(approver)]
    if detector is not None:
        cfg = deployment.harm_detector or {}
        principles.append(HarmGuard(
            detector, block_threshold=float(cfg.get("block_threshold", 0.5)),
            halt_threshold=cfg.get("halt_threshold"),
        ))
    return AgentLoop(
        harness, registry, PrincipleHook(principles), AuditLog(state_dir / "audit.jsonl"), policy,
        max_steps=deployment.max_steps, importance=build_importance(deployment.importance),
    )

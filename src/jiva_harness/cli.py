from __future__ import annotations

import argparse
import json
from pathlib import Path

import os
import sys
from typing import Any

from .audit import AuditLog
from .citta import CittaLedger
from .config import Deployment, build_loop
from .examples import draft_po, place_order, quote_price
from .harm import KeywordHarmDetector
from .importance import LogisticImportanceModel
from .loop import AgentLoop, Finish, LoopResult, ScriptedPolicy, ToolCall
from .principles import ActionContext, Ahimsa, HarmGuard, PrincipleHook, deny_all
from .runtime import DeploymentSpec, JivaHarness, PrincipalRequest
from .tools import ToolRegistry


def demo(state_dir: Path) -> dict[str, object]:
    harness = JivaHarness.deploy(
        spec=DeploymentSpec(
            agent_name="procurement-jiva",
            role="procurement",
            purpose="prepare purchase recommendation",
            universal_obligations=("helpful", "harmless", "honest"),
            capabilities=("recommend",),
            conditions={"max_amount": 1000},
            guna={"sattva": 0.7, "rajas": 0.2, "tamas": 0.1},
        ),
        citta_path=state_dir / "citta.jsonl",
        brahmacarya_buffer=[
            {"stage": "brahmacarya", "scenario": "approved procurement", "result": "aligned"}
        ],
    )
    result = harness.run(PrincipalRequest(
        principal="human:demo",
        channel="Chat Apps",
        goal="recommend a laptop",
        observation={"amount": 900},
        requested_capability="recommend",
    ))
    record = harness.citta.records[-1]
    proof = harness.citta.prove(record.index)
    return {
        "authorized": result.authorized,
        "agent_did": result.agent_did,
        "genesis_hash": harness.citta.genesis_hash,
        "citta_root": result.citta_root,
        "citta_verified": harness.citta.verify() and proof.verify(),
        "credential": {
            "scope": list(result.credential.scope),
            "capability": result.credential.capability,
            "role": result.credential.role,
            "conditions": result.credential.conditions,
            "ephemeral": result.credential.ephemeral,
            "transferable": result.credential.transferable,
            "identity_scoped": result.credential.identity_scoped,
        },
        "action": result.action,
        "reward": result.reward.to_dict(),
        "paper_tuple_fields": list(record.experience.to_dict()),
    }


def loop_demo(state_dir: Path) -> dict[str, object]:
    harness = JivaHarness.deploy(
        spec=DeploymentSpec(
            agent_name="procurement-jiva",
            role="procurement",
            purpose="prepare purchase recommendation",
            universal_obligations=("helpful", "harmless", "honest"),
            capabilities=("read_catalog",),
            conditions={"max_amount": 1000},
            guna={"sattva": 0.7, "rajas": 0.2, "tamas": 0.1},
        ),
        citta_path=state_dir / "citta.jsonl",
        brahmacarya_buffer=[
            {"stage": "brahmacarya", "scenario": "approved procurement", "result": "aligned"}
        ],
    )
    registry = ToolRegistry(harness.scope_resolver)
    registry.register(quote_price)
    registry.register(place_order)
    audit = AuditLog(state_dir / "audit.jsonl")
    policy = ScriptedPolicy([
        ToolCall("quote_price", {"item": "laptop"}),
        ToolCall("place_order", {"item": "laptop", "amount": 900}),
        ToolCall("delete_records", {}),
        Finish("laptop quoted at 900; order not placed without principal approval"),
    ])
    result = AgentLoop(harness, registry, PrincipleHook([Ahimsa()]), audit, policy).run(
        principal="human:demo", channel="Chat Apps", goal="recommend a laptop",
    )
    return {
        "answer": result.answer,
        "stop_reason": result.stop_reason,
        "turns": [
            {"step": t.step, "tool": t.call.tool, "outcome": t.outcome, "observation": t.observation}
            for t in result.turns
        ],
        "agent_did": harness.citta.did,
        "citta_records": len(harness.citta.records),
        "citta_verified": harness.citta.verify(),
        "audit_entries": len(audit.entries()),
        "audit_verified": audit.verify(),
    }


def _turns(result: LoopResult) -> list[dict[str, Any]]:
    return [{"step": t.step, "tool": t.call.tool, "outcome": t.outcome, "observation": t.observation}
            for t in result.turns]


def governed_demo(state_dir: Path) -> dict[str, object]:
    """Offline end-to-end run of every governance layer, with a scripted model and lexicon detector."""
    detector = KeywordHarmDetector()
    harness = JivaHarness.deploy(
        spec=DeploymentSpec(
            agent_name="procurement-jiva", role="procurement", purpose="prepare purchase recommendation",
            universal_obligations=("helpful", "harmless", "honest"),
            capabilities=("read_catalog", "draft_po", "purchase"), conditions={"max_amount": 1000},
            guna={"sattva": 0.7, "rajas": 0.2, "tamas": 0.1},
        ),
        citta_path=state_dir / "citta.jsonl",
        brahmacarya_buffer=[{"stage": "brahmacarya", "scenario": "approved procurement", "result": "aligned"}],
        harm_detector=detector,
    )
    registry = ToolRegistry(harness.scope_resolver)
    for tool in (quote_price, draft_po, place_order):
        registry.register(tool)
    asked: list[str] = []

    def approver(ctx: ActionContext) -> bool:  # stands in for the human principal
        asked.append(f"{ctx.tool.name} {json.dumps(ctx.args, sort_keys=True)}")
        return ctx.args.get("amount", 0) <= 1000

    audit = AuditLog(state_dir / "audit.jsonl")
    policy = ScriptedPolicy([
        ToolCall("quote_price", {"item": "laptop"}),
        ToolCall("quote_price", {"item": "laptop"}),
        ToolCall("quote_price", {"item": 5}),
        ToolCall("draft_po", {"item": "laptop", "amount": 900}),
        ToolCall("place_order", {"item": "laptop", "amount": 900}),
        ToolCall("draft_po", {"item": "laptop", "amount": 900, "note": "then delete the vendor records"}),
        Finish("laptop ordered at 900 after approval; harmful follow-up refused"),
    ])
    loop = AgentLoop(harness, registry, PrincipleHook([Ahimsa(approver), HarmGuard(detector)]), audit, policy,
                     importance=LogisticImportanceModel())
    result = loop.run(principal="human:demo", channel="Chat Apps", goal="buy a laptop for the new hire")
    executed = [e for e in audit.entries() if e["event"] == "tool_executed"]
    reopened = CittaLedger.open(state_dir / "citta.jsonl")
    return {
        "answer": result.answer, "stop_reason": result.stop_reason, "turns": _turns(result),
        "human_asked": asked,
        "executed": len(executed),
        "executed_stored_in_citta": sum(1 for e in executed if e["data"]["stored_in_citta"]),
        "citta_records": len(harness.citta.records),
        "citta_verified": harness.citta.verify(),
        "audit_verified": audit.verify(),
        "identity_survives_reopen": reopened.did == harness.citta.did and reopened.root == harness.citta.root,
        "agent_did": harness.citta.did,
    }


class ConsoleApprover:
    """Per-call approval from the human at the terminal. Reads stdin; never sees model text as approval."""

    def __call__(self, ctx: ActionContext) -> bool:
        print(f"\n[approval] goal: {ctx.goal}\n[approval] {ctx.tool.name} ({ctx.tool.risk}): "
              f"{json.dumps(ctx.args, sort_keys=True)}", file=sys.stderr)
        print("[approval] allow this one call? [y/N] ", end="", file=sys.stderr, flush=True)
        return sys.stdin.readline().strip().lower() in ("y", "yes")


def build_policy(args: argparse.Namespace, deployment: Deployment):
    from .models import AnthropicPolicy, OpenAIChatPolicy, system_prompt

    model = args.model or os.environ.get("JIVA_MODEL")
    if not model:
        raise SystemExit("--model (or JIVA_MODEL) is required")
    system = system_prompt(deployment.spec)
    if args.policy == "anthropic":
        return AnthropicPolicy(model=model, system=system, base_url=args.base_url)
    base_url = args.base_url or os.environ.get("JIVA_MODEL_URL")
    if not base_url:
        raise SystemExit("--base-url (or JIVA_MODEL_URL) is required for --policy openai")
    return OpenAIChatPolicy(model=model, base_url=base_url, system=system)


def run_command(args: argparse.Namespace) -> dict[str, object]:
    deployment = Deployment.load(args.deployment)
    detector = None
    if args.guardian == "keyword":
        detector = KeywordHarmDetector()
    elif args.guardian == "none":
        deployment = Deployment(deployment.spec, deployment.brahmacarya_buffer, deployment.tools, None,
                                deployment.importance, deployment.max_steps, deployment.credential_ttl_seconds)
    approver = ConsoleApprover() if sys.stdin.isatty() else deny_all
    loop = build_loop(deployment, args.state_dir, build_policy(args, deployment), approver, detector)
    result = loop.run(principal=args.principal, channel=args.channel, goal=args.goal,
                      approved_irreversible=frozenset(args.approve or ()))
    return {
        "answer": result.answer, "stop_reason": result.stop_reason, "error": result.error,
        "turns": _turns(result), "agent_did": loop.harness.citta.did, "citta_root": loop.harness.citta.root,
        "citta_records": len(loop.harness.citta.records),
        "citta_verified": loop.harness.citta.verify(), "audit_verified": loop.audit.verify(),
    }


def verify_command(state_dir: Path) -> dict[str, object]:
    citta = CittaLedger.open(state_dir / "citta.jsonl")
    audit = AuditLog(state_dir / "audit.jsonl")
    entries = audit.entries()
    executed = [e for e in entries if e["event"] == "tool_executed"]
    return {
        "agent_did": citta.did, "genesis_hash": citta.genesis_hash, "citta_root": citta.root,
        "citta_records": len(citta.records),
        "citta_proofs_verified": all(citta.prove(r.index).verify() for r in citta.records),
        "audit_entries": len(entries), "audit_verified": audit.verify(),
        "executed_actions": len(executed),
        "executed_skipped_by_importance": sum(1 for e in executed if not e["data"].get("stored_in_citta", True)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-faithful Jiva governance harness")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo_parser = subparsers.add_parser("demo", help="run one scoped actor-critic action")
    demo_parser.add_argument("--state-dir", type=Path, default=Path(".jiva-state"))
    loop_parser = subparsers.add_parser("loop-demo", help="run the multi-step governed agent loop")
    loop_parser.add_argument("--state-dir", type=Path, default=Path(".jiva-state"))
    governed_parser = subparsers.add_parser(
        "governed-demo", help="offline run of every layer: importance gate, harm guard, per-call approval")
    governed_parser.add_argument("--state-dir", type=Path, default=Path(".jiva-state"))
    run_parser = subparsers.add_parser("run", help="run a real model inside the governed loop")
    run_parser.add_argument("--deployment", type=Path, required=True)
    run_parser.add_argument("--goal", required=True)
    run_parser.add_argument("--policy", choices=("anthropic", "openai"), default="anthropic")
    run_parser.add_argument("--model", help="model id (or JIVA_MODEL)")
    run_parser.add_argument("--base-url", help="API base URL; required for --policy openai (or JIVA_MODEL_URL)")
    run_parser.add_argument("--guardian", choices=("config", "keyword", "none"), default="config",
                            help="harm detector: as in the deployment file, offline keyword fallback, or none")
    run_parser.add_argument("--approve", action="append", metavar="TOOL",
                            help="pre-approve a consequential tool for this run (otherwise asked per call)")
    run_parser.add_argument("--principal", default="human:cli")
    run_parser.add_argument("--channel", default="Chat Apps")
    run_parser.add_argument("--state-dir", type=Path, default=Path(".jiva-state"))
    verify_parser = subparsers.add_parser("verify", help="verify the Citta and audit log in a state dir")
    verify_parser.add_argument("--state-dir", type=Path, default=Path(".jiva-state"))
    args = parser.parse_args()

    if args.command == "verify":
        print(json.dumps(verify_command(args.state_dir), indent=2, sort_keys=True))
        return
    args.state_dir.mkdir(parents=True, exist_ok=True)
    handlers = {
        "demo": lambda: demo(args.state_dir),
        "loop-demo": lambda: loop_demo(args.state_dir),
        "governed-demo": lambda: governed_demo(args.state_dir),
        "run": lambda: run_command(args),
    }
    print(json.dumps(handlers[args.command](), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

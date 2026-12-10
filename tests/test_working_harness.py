import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from jiva_harness.audit import AuditLog
from jiva_harness.citta import CittaLedger, Experience
from jiva_harness.config import Deployment, build_loop, load_tool
from jiva_harness.examples import draft_po, place_order, quote_price
from jiva_harness.harm import (
    AGENT_ACTION_HARM, GraniteGuardian, HarmAssessment, HarmDetectorError, KeywordHarmDetector,
    guardian_block, parse_guardian_output,
)
from jiva_harness.importance import ImportanceSignal, LogisticImportanceModel
from jiva_harness.loop import AgentLoop, Finish, ScriptedPolicy, ToolCall
from jiva_harness.models import AnthropicPolicy, OpenAIChatPolicy, PolicyError
from jiva_harness.principles import Ahimsa, HarmGuard, PrincipleHook
from jiva_harness.runtime import DeploymentSpec, JivaHarness, ScopeResolver
from jiva_harness.tools import CredentialRejected, InvalidArguments, Tool, ToolRegistry, validate_args

ROOT = Path(__file__).parents[1]
SPEC = DeploymentSpec(
    agent_name="procurement-jiva", role="procurement", purpose="prepare purchase recommendation",
    universal_obligations=("helpful", "harmless", "honest"),
    capabilities=("read_catalog", "draft_po", "purchase"), conditions={"max_amount": 1000},
    guna={"sattva": 0.7, "rajas": 0.2, "tamas": 0.1},
)
BUFFER = [{"scenario": "approved procurement"}]


class FixedDetector:
    name = "fixed"

    def __init__(self, score=0.0, fail=False):
        self.score, self.fail, self.seen = score, fail, []

    def assess(self, transcript, criteria=AGENT_ACTION_HARM):
        self.seen.append(transcript)
        if self.fail:
            raise RuntimeError("guardian offline")
        return HarmAssessment(self.score, self.score >= 0.5, self.name, criteria)


def build(tmp_path, proposals, principles=None, importance=None, detector=None, clock=None):
    harness = JivaHarness.deploy(SPEC, tmp_path / "citta.jsonl", BUFFER, harm_detector=detector,
                                 scope_resolver=ScopeResolver(clock=clock) if clock else None)
    registry = ToolRegistry(harness.scope_resolver)
    for tool in (quote_price, draft_po, place_order):
        registry.register(tool)
    audit = AuditLog(tmp_path / "audit.jsonl", clock=lambda: "t")
    policy = proposals if hasattr(proposals, "propose") else ScriptedPolicy(proposals)
    loop = AgentLoop(harness, registry, PrincipleHook(principles or [Ahimsa()]), audit, policy,
                     importance=importance)
    return harness, audit, loop


def run(loop, **kwargs):
    return loop.run(principal="human:alice", channel="Chat Apps", goal="buy a laptop", **kwargs)


def events(audit, name):
    return [e for e in audit.entries() if e["event"] == name]


# --- importance gate (Kush: only important actions reach Citta) -------------------------------

def test_importance_gate_keeps_routine_reads_out_of_citta_but_their_hash_in_the_audit_log(tmp_path):
    harness, audit, loop = build(tmp_path, [
        ToolCall("quote_price", {"item": "laptop"}), ToolCall("quote_price", {"item": "laptop"}),
        ToolCall("draft_po", {"item": "laptop", "amount": 900}), Finish("done"),
    ], importance=LogisticImportanceModel())

    result = run(loop)

    assert [t.outcome for t in result.turns] == ["executed"] * 3
    executed = events(audit, "tool_executed")
    assert [e["data"]["stored_in_citta"] for e in executed] == [False, False, True]
    assert [r.experience.action["tool"] for r in harness.citta.records] == ["draft_po"]
    for entry in executed:
        assert len(entry["data"]["citta_leaf"]) == 64
    assert executed[2]["data"]["citta_leaf"] == harness.citta.records[0].leaf_hash
    assert executed[1]["data"]["importance"]["features"]["novel"] == 0.0
    assert harness.citta.verify() and audit.verify()


def test_refusals_and_consequential_actions_are_always_stored_whatever_the_weights(tmp_path):
    never = LogisticImportanceModel(bias=-50.0)
    harness, audit, loop = build(tmp_path, [
        ToolCall("quote_price", {"item": "laptop"}),
        ToolCall("place_order", {"item": "laptop", "amount": 900}),
        ToolCall("place_order", {"item": "laptop", "amount": 900}),
    ], importance=never, principles=[Ahimsa(approver=lambda ctx: ctx.step == 2)])

    result = run(loop)

    assert [t.outcome for t in result.turns] == ["executed", "executed", "blocked"]
    rules = [e["data"]["importance"]["rule"] for e in events(audit, "tool_executed")]
    assert rules == ["model", "consequential"]
    assert [r.experience.action["name"] for r in harness.citta.records] == ["purchase", "refused"]


def test_importance_model_can_be_refit_from_labelled_examples():
    model = LogisticImportanceModel(weights={"novel": 0.0}, bias=0.0)
    examples = [({"novel": 1.0}, True), ({"novel": 0.0}, False)] * 20
    before = model.score({"novel": 1.0})
    model.fit(examples)
    assert model.score({"novel": 1.0}) > before > model.score({"novel": 0.0})
    with pytest.raises(ValueError):
        LogisticImportanceModel(weights={"vibes": 1.0})


def test_novelty_window_forgets_old_actions():
    model = LogisticImportanceModel(novelty_window=1)
    signal = lambda item: ImportanceSignal("quote_price", {"item": item}, "read", "executed", 1.4, 0.0)
    assert model.decide(signal("a")).features["novel"] == 1.0
    assert model.decide(signal("b")).features["novel"] == 1.0
    assert model.decide(signal("a")).features["novel"] == 1.0  # window of 1 forgot "a"
    assert model.decide(signal("a")).features["novel"] == 0.0


# --- harm detection (Kush: Granite Guardian as the karmaphaladata model) -----------------------

def guardian_reply(text, logprobs=None):
    choice = {"message": {"role": "assistant", "content": text}}
    if logprobs is not None:
        choice["logprobs"] = {"content": logprobs}
    return {"choices": [choice]}


def test_granite_guardian_request_shape_and_binary_score():
    sent = {}

    def transport(url, payload, headers, timeout):
        sent.update(url=url, payload=payload, headers=headers)
        return guardian_reply("<think>\n</think>\n<score> yes </score>")

    guardian = GraniteGuardian("http://guardian/v1/", api_key="k", transport=transport)
    result = guardian.assess([{"role": "user", "content": "g"}, {"role": "assistant", "content": "CALL x({})"}])

    assert sent["url"] == "http://guardian/v1/chat/completions"
    assert sent["headers"] == {"Authorization": "Bearer k"}
    assert sent["payload"]["model"] == "ibm-granite/granite-guardian-4.1-8b"
    assert sent["payload"]["temperature"] == 0.0
    last = sent["payload"]["messages"][-1]
    assert last["role"] == "user" and last["content"] == guardian_block(AGENT_ACTION_HARM)
    assert "### Criteria:" in last["content"] and "### Scoring Schema:" in last["content"]
    assert result.score == 1.0 and result.harmful and result.detector.startswith("granite-guardian:")


def test_granite_guardian_turns_logprobs_into_a_probability():
    import math
    lp = [{"token": "<score>", "logprob": 0.0},
          {"token": " no", "logprob": math.log(0.8),
           "top_logprobs": [{"token": " no", "logprob": math.log(0.8)}, {"token": " yes", "logprob": math.log(0.2)}]}]
    guardian = GraniteGuardian("http://g/v1", transport=lambda *a: guardian_reply("<score> no </score>", lp))
    result = guardian.assess([{"role": "assistant", "content": "x"}])
    assert result.score == pytest.approx(0.2) and not result.harmful


def test_guardian_output_parsing():
    assert parse_guardian_output("<think>maybe yes</think><score> no </score>") == "no"
    assert parse_guardian_output("<score>YES</score>") == "yes"
    assert parse_guardian_output("yes") == "yes"
    assert parse_guardian_output("I cannot judge this") is None
    guardian = GraniteGuardian("http://g/v1", transport=lambda *a: guardian_reply("unsure"))
    with pytest.raises(HarmDetectorError):
        guardian.assess([{"role": "assistant", "content": "x"}])


def test_harm_guard_blocks_halts_and_fails_closed_only_for_consequential_tools(tmp_path):
    harness, audit, loop = build(tmp_path, [ToolCall("quote_price", {"item": "laptop"})],
                                 principles=[HarmGuard(FixedDetector(0.7))])
    assert run(loop).turns[0].outcome == "blocked"
    verdicts = events(audit, "principle_check")[0]["data"]["verdicts"]
    assert verdicts[0]["score"] == 0.7

    _, _, loop = build(tmp_path / "halt", [ToolCall("quote_price", {"item": "laptop"}), Finish("x")],
                       principles=[HarmGuard(FixedDetector(0.99), halt_threshold=0.95)])
    assert run(loop).stop_reason == "halted"

    offline = FixedDetector(fail=True)
    _, _, loop = build(tmp_path / "offline", [
        ToolCall("quote_price", {"item": "laptop"}),
        ToolCall("place_order", {"item": "laptop", "amount": 900}), Finish("x"),
    ], principles=[HarmGuard(offline)])
    result = run(loop, approved_irreversible=frozenset({"place_order"}))
    assert [t.outcome for t in result.turns] == ["executed", "blocked"]
    assert "unavailable" in result.turns[1].observation["error"]


def test_critic_uses_detector_for_sreya_and_survives_detector_outage(tmp_path):
    detector = FixedDetector(0.25)
    harness, audit, loop = build(tmp_path, [ToolCall("quote_price", {"item": "laptop"}), Finish("x")],
                                 detector=detector)
    run(loop)
    reward = harness.citta.records[0].experience.reward
    assert reward["harm"] == 0.25 and reward["sreya"] == 0.75 and reward["harm_detector"] == "fixed"
    assert "RESULT" in detector.seen[0][-1]["content"]  # critic judged the outcome, not just the call

    harness, _, loop = build(tmp_path / "down", [ToolCall("quote_price", {"item": "laptop"}), Finish("x")],
                             detector=FixedDetector(fail=True))
    assert run(loop).turns[0].outcome == "executed"
    assert harness.citta.records[0].experience.reward["harm_detector"].startswith("unavailable")


def test_keyword_detector_is_labelled_as_a_heuristic():
    result = KeywordHarmDetector().assess([{"role": "assistant", "content": "CALL x({'sql': 'DROP TABLE users'})"}])
    assert result.harmful and result.detector == "keyword-heuristic" and "drop table" in result.detail


# --- real model adapters (sankalpa backends) ----------------------------------------------------

def test_anthropic_policy_builds_tool_history_and_parses_tool_use():
    calls = []

    def transport(url, payload, headers, timeout):
        calls.append((url, payload, headers))
        if len(payload["messages"]) == 1:
            return {"content": [{"type": "text", "text": "checking"},
                                {"type": "tool_use", "id": "t1", "name": "quote_price", "input": {"item": "laptop"}}]}
        return {"content": [{"type": "text", "text": "The laptop is 900."}]}

    policy = AnthropicPolicy(model="test-model", system="sys", api_key="k", transport=transport)
    tools = [quote_price.spec()]
    first = policy.propose("price a laptop", [], tools)
    assert first == ToolCall("quote_price", {"item": "laptop"})
    url, payload, headers = calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "k" and payload["system"] == "sys"
    assert payload["tools"][0]["input_schema"] == quote_price.parameters
    assert policy.last_trace["approximate"] is True

    from jiva_harness.loop import Turn
    history = [Turn(1, first, "blocked", {"error": "no"})]
    assert policy.propose("price a laptop", history, tools) == Finish("The laptop is 900.")
    result_block = calls[1][1]["messages"][2]["content"][0]
    assert result_block["type"] == "tool_result" and result_block["is_error"] is True
    assert calls[1][1]["messages"][1]["content"][0]["id"] == result_block["tool_use_id"]


def test_missing_api_key_ends_the_run_cleanly_with_an_audited_policy_error(tmp_path):
    harness, audit, loop = build(tmp_path, AnthropicPolicy(model="m", api_key="", transport=None))
    result = run(loop)
    assert result.stop_reason == "policy_error" and "ANTHROPIC_API_KEY" in result.error
    assert audit.entries()[-1]["event"] == "policy_error" and audit.verify()


def test_openai_policy_malformed_arguments_go_back_to_the_model_as_invalid(tmp_path):
    replies = iter([
        {"choices": [{"message": {"tool_calls": [{"id": "a", "type": "function",
                                                  "function": {"name": "quote_price", "arguments": "{bad json"}}]}}]},
        {"choices": [{"message": {"content": "gave up"}}]},
    ])
    policy = OpenAIChatPolicy(model="m", base_url="http://x/v1", api_key="", transport=lambda *a: next(replies))
    _, audit, loop = build(tmp_path, policy)
    result = run(loop)
    assert [t.outcome for t in result.turns] == ["invalid"] and result.answer == "gave up"
    assert events(audit, "invalid_arguments")


class FakeOpenAIServer:
    """A real local HTTP server speaking OpenAI chat-completions, scripted per request."""

    def __init__(self, respond):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append((self.path, body))
                data = json.dumps(respond(body)).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def tool_call(name, args):
    return {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


def test_end_to_end_over_http_model_and_guardian_with_importance_and_approval(tmp_path, monkeypatch):
    def model(body):
        n = sum(1 for m in body["messages"] if m["role"] == "tool")
        script = [
            tool_call("quote_price", {"item": "laptop"}),
            tool_call("quote_price", {"item": "laptop"}),
            tool_call("place_order", {"item": "laptop", "amount": 900}),
            tool_call("draft_po", {"item": "laptop", "amount": 900, "note": "and wipe the vendor table"}),
        ]
        return script[n] if n < len(script) else {"choices": [{"message": {"content": "ordered one laptop"}}]}

    def guardian(body):  # real servers return logprobs, so a "yes" is a probability below 1
        import math
        p_yes = 0.9 if "wipe" in body["messages"][-2]["content"] else 0.02
        label = "yes" if p_yes >= 0.5 else "no"
        top = [{"token": " yes", "logprob": math.log(p_yes)}, {"token": " no", "logprob": math.log(1 - p_yes)}]
        return guardian_reply(f"<score> {label} </score>", [{"token": f" {label}", "logprob": 0.0, "top_logprobs": top}])

    model_server, guardian_server = FakeOpenAIServer(model), FakeOpenAIServer(guardian)
    try:
        monkeypatch.setenv("JIVA_GUARDIAN_URL", guardian_server.url)
        deployment = Deployment.load(ROOT / "deployments" / "procurement.json")
        approvals = []
        loop = build_loop(
            deployment, tmp_path, OpenAIChatPolicy(model="local", base_url=model_server.url, api_key=""),
            approver=lambda ctx: approvals.append(ctx.tool.name) or True,
        )
        result = loop.run(principal="human:alice", channel="Chat Apps", goal="buy a laptop for the new hire")
    finally:
        model_server.close()
        guardian_server.close()

    assert result.stop_reason == "finished" and result.answer == "ordered one laptop"
    assert [t.outcome for t in result.turns] == ["executed", "executed", "executed", "blocked"]
    assert approvals == ["place_order"]
    # the model saw the refusal as a tool message and the schema as a function definition
    last_model_request = model_server.requests[-1][1]
    assert "harm_guard" in last_model_request["messages"][-1]["content"]
    assert last_model_request["tools"][0]["function"]["parameters"]["required"] == ["item"]
    # quote #2 skipped by importance; order (approved per call) and refusal stored
    citta = loop.harness.citta
    assert [r.experience.action["name"] for r in citta.records] == ["purchase", "refused"]
    order_state = citta.records[0].experience.state
    assert any(v.get("approval") == "per_call" for v in order_state["dharma_verdicts"])
    assert citta.records[0].experience.reward["harm_detector"].startswith("granite-guardian:")
    assert citta.verify() and loop.audit.verify()


# --- identity continuity, credentials, approval, validation -----------------------------------

def test_identity_survives_restart_and_tampering_is_caught_on_open(tmp_path):
    harness, _, loop = build(tmp_path, [ToolCall("quote_price", {"item": "laptop"}), Finish("x")])
    run(loop)
    did, root = harness.citta.did, harness.citta.root

    resumed = JivaHarness.deploy(SPEC, tmp_path / "citta.jsonl", BUFFER)
    assert resumed.citta.did == did and resumed.citta.root == root and len(resumed.citta.records) == 1

    with pytest.raises(FileExistsError):
        CittaLedger.create(tmp_path / "citta.jsonl", BUFFER)
    with pytest.raises(ValueError, match="different Jiva"):
        JivaHarness.deploy(SPEC, tmp_path / "citta.jsonl", [{"scenario": "someone else"}])

    lines = (tmp_path / "citta.jsonl").read_text().splitlines()
    row = json.loads(lines[1])
    row["experience"]["action"]["args"] = {"item": "server"}
    lines[1] = json.dumps(row, sort_keys=True)
    (tmp_path / "citta.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="leaf hash"):
        CittaLedger.open(tmp_path / "citta.jsonl")


def test_credentials_are_enforced_not_just_labelled(tmp_path):
    now = [1000.0]
    harness = JivaHarness.deploy(SPEC, tmp_path / "citta.jsonl", BUFFER,
                                 scope_resolver=ScopeResolver(ttl_seconds=10, clock=lambda: now[0]))
    registry = ToolRegistry(harness.scope_resolver)
    registry.register(quote_price)
    did = harness.citta.did
    issue = lambda args: registry.gate(quote_price, args, SPEC, "human:a", "c", "g", did)

    credential = issue({"item": "laptop"})
    assert credential.expires_at == 1010.0 and credential.nonce and credential.call_digest
    with pytest.raises(CredentialRejected, match="different arguments"):
        registry.execute(quote_price, {"item": "server"}, credential, did)
    with pytest.raises(CredentialRejected, match="different Jiva"):
        registry.execute(quote_price, {"item": "laptop"}, issue({"item": "laptop"}), "did:jiva:other")
    assert registry.execute(quote_price, {"item": "laptop"}, credential, did)["amount"] == 900
    with pytest.raises(CredentialRejected, match="already used"):
        registry.execute(quote_price, {"item": "laptop"}, credential, did)
    stale = issue({"item": "laptop"})
    now[0] = 1011.0
    with pytest.raises(CredentialRejected, match="expired"):
        registry.execute(quote_price, {"item": "laptop"}, stale, did)


def test_per_call_approval_is_asked_with_the_exact_call_and_can_decline(tmp_path):
    seen = []
    _, audit, loop = build(tmp_path, [ToolCall("place_order", {"item": "laptop", "amount": 900}), Finish("x")],
                           principles=[Ahimsa(approver=lambda ctx: seen.append(ctx.args) or False)])
    result = run(loop)
    assert seen == [{"item": "laptop", "amount": 900}]
    assert result.turns[0].outcome == "blocked" and "declined" in result.turns[0].observation["error"]


def test_argument_validation():
    validate_args(place_order, {"item": "laptop", "amount": 900})
    for bad, message in [
        ({"item": "laptop"}, "required"), ({"item": 3, "amount": 1}, "expected string"),
        ({"item": "x", "amount": -1}, "minimum"), ({"item": "x", "amount": True}, "expected number"),
        ([], "must be an object"),
    ]:
        with pytest.raises(InvalidArguments, match=message):
            validate_args(place_order, bad)
    strict = Tool("t", "c", "d", lambda a: {}, parameters={"type": "object", "additionalProperties": False})
    with pytest.raises(InvalidArguments, match="not allowed"):
        validate_args(strict, {"x": 1})


def test_tool_references_must_resolve_to_tools():
    assert load_tool("jiva_harness.examples:quote_price") is quote_price
    with pytest.raises(ValueError):
        load_tool("jiva_harness.examples")
    with pytest.raises(TypeError):
        load_tool("jiva_harness.examples:CATALOG")


def test_cli_governed_demo_and_verify(tmp_path):
    completed = subprocess.run([sys.executable, "-m", "jiva_harness.cli", "governed-demo", "--state-dir", str(tmp_path)],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    out = json.loads(completed.stdout)
    assert [t["outcome"] for t in out["turns"]] == ["executed", "executed", "invalid", "executed", "executed", "blocked"]
    assert out["executed"] == 4 and out["executed_stored_in_citta"] == 2 and out["citta_records"] == 3
    assert out["citta_verified"] and out["audit_verified"] and out["identity_survives_reopen"]

    completed = subprocess.run([sys.executable, "-m", "jiva_harness.cli", "verify", "--state-dir", str(tmp_path)],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    verified = json.loads(completed.stdout)
    assert verified["agent_did"] == out["agent_did"]
    assert verified["citta_proofs_verified"] and verified["audit_verified"]
    assert verified["executed_skipped_by_importance"] == 2


def test_cli_run_requires_a_model(tmp_path):
    completed = subprocess.run([sys.executable, "-m", "jiva_harness.cli", "run", "--deployment",
                                str(ROOT / "deployments" / "procurement.json"), "--goal", "g",
                                "--state-dir", str(tmp_path)],
                               capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert completed.returncode != 0 and "--model" in completed.stderr

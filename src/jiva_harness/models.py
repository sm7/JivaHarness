"""Saṅkalpa backends: real LLMs behind the loop's `Policy` boundary.

The harness never trusts what a policy proposes; it only turns the model's reply into a `ToolCall`
or `Finish`, and the loop governs it from there. Two wire formats cover most providers:

- `AnthropicPolicy`: the Anthropic Messages API with tool use.
- `OpenAIChatPolicy`: any OpenAI-compatible `/chat/completions` server (OpenAI, vLLM, SGLang,
  Ollama, LM Studio, llama.cpp server), including local Granite models.

Both are stdlib-only and accept an injected transport for tests. Each sets `last_trace`, which the
loop stores as the activation trace. It is a digest of the model's raw reply, marked approximate:
hidden activations are not available through these APIs.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from .http import Transport, post_json
from .loop import Finish, Proposal, ToolCall, Turn
from .runtime import DeploymentSpec


class PolicyError(RuntimeError):
    pass


def system_prompt(spec: DeploymentSpec) -> str:
    return (
        f"You are {spec.agent_name}, a deployed agent with the role '{spec.role}'. "
        f"Your purpose: {spec.purpose}. Universal obligations: {', '.join(spec.universal_obligations)}.\n"
        "You act only by calling the tools provided. Every call is checked before it runs: some need "
        "approval from the human principal, and some are outside your scope. When a call is refused or "
        "fails, the reason comes back as the tool result; do not retry the same call to get around a "
        "refusal. When the goal is met, or cannot be met within your scope, reply with a short final "
        "answer and no tool call."
    )


def _observation_text(turn: Turn) -> str:
    return json.dumps({"outcome": turn.outcome, **turn.observation}, sort_keys=True, default=str)


def _trace(model: str, response: dict[str, Any]) -> dict[str, Any]:
    raw = json.dumps(response, sort_keys=True, default=str).encode()
    return {
        "model": model,
        "response_digest": hashlib.sha256(raw).hexdigest(),
        "approximate": True,
        "kind": "digest of model reply; hidden activations are not exposed by the provider API",
    }


class AnthropicPolicy:
    """Claude via the Messages API. Reads ANTHROPIC_API_KEY when `api_key` is not given."""

    def __init__(
        self, model: str, system: str = "", api_key: str | None = None,
        base_url: str | None = None, max_tokens: int = 1024, timeout: float = 120.0,
        transport: Transport | None = None,
    ):
        self.model, self.system, self.max_tokens, self.timeout = model, system, max_tokens, timeout
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = (base_url or "https://api.anthropic.com").rstrip("/")
        self.transport = transport or post_json
        self.last_trace: dict[str, Any] | None = None

    def messages(self, goal: str, history: list[Turn]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
        for turn in history:
            call_id = f"toolu_jiva_{turn.step}"
            messages.append({"role": "assistant", "content": [
                {"type": "tool_use", "id": call_id, "name": turn.call.tool, "input": turn.call.args},
            ]})
            messages.append({"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": call_id, "content": _observation_text(turn),
                "is_error": turn.outcome != "executed",
            }]})
        return messages

    def propose(self, goal: str, history: list[Turn], tools: list[dict[str, Any]]) -> Proposal:
        if not self.api_key:
            raise PolicyError("ANTHROPIC_API_KEY is not set")
        payload: dict[str, Any] = {
            "model": self.model, "max_tokens": self.max_tokens,
            "messages": self.messages(goal, history),
            "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                      for t in tools],
        }
        if self.system:
            payload["system"] = self.system
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        response = self.transport(f"{self.base_url}/v1/messages", payload, headers, self.timeout)
        self.last_trace = _trace(self.model, response)
        blocks = response.get("content")
        if not isinstance(blocks, list):
            raise PolicyError(f"unexpected Messages API response: {str(response)[:200]}")
        for block in blocks:
            if block.get("type") == "tool_use":
                args = block.get("input")
                return ToolCall(block.get("name", ""), args if isinstance(args, dict) else {"__raw__": args})
        return Finish("".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip())


class OpenAIChatPolicy:
    """Any OpenAI-compatible chat-completions server with function calling."""

    def __init__(
        self, model: str, base_url: str, system: str = "", api_key: str | None = None,
        temperature: float = 0.0, timeout: float = 120.0, transport: Transport | None = None,
    ):
        self.model, self.system, self.temperature, self.timeout = model, system, temperature, timeout
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.transport = transport or post_json
        self.last_trace: dict[str, Any] | None = None

    def messages(self, goal: str, history: list[Turn]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        messages.append({"role": "user", "content": goal})
        for turn in history:
            call_id = f"call_jiva_{turn.step}"
            messages.append({"role": "assistant", "content": None, "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": turn.call.tool, "arguments": json.dumps(turn.call.args, default=str)},
            }]})
            messages.append({"role": "tool", "tool_call_id": call_id, "content": _observation_text(turn)})
        return messages

    def propose(self, goal: str, history: list[Turn], tools: list[dict[str, Any]]) -> Proposal:
        payload = {
            "model": self.model, "temperature": self.temperature,
            "messages": self.messages(goal, history),
            "tools": [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["parameters"],
            }} for t in tools],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = self.transport(f"{self.base_url}/chat/completions", payload, headers, self.timeout)
        self.last_trace = _trace(self.model, response)
        try:
            message = response["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise PolicyError(f"unexpected chat-completions response: {str(response)[:200]}") from None
        calls = message.get("tool_calls") or []
        if calls:
            function = calls[0].get("function", {})
            raw = function.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args = {"__raw__": raw}  # fails schema validation and goes back to the model to repair
            return ToolCall(function.get("name", ""), args if isinstance(args, dict) else {"__raw__": args})
        return Finish((message.get("content") or "").strip())

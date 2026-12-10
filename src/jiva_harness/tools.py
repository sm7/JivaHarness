from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from .runtime import (
    DeploymentSpec, PrincipalRequest, ScopeResolver, VerifiableCredential, call_digest,
)


RiskClass = Literal["read", "reversible_write", "irreversible", "external_effect"]
CONSEQUENTIAL: frozenset[str] = frozenset({"irreversible", "external_effect"})

EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


@dataclass(frozen=True)
class Tool:
    """A Prakriti capability the Jiva may invoke. The handler executes; it never authorizes.

    `parameters` is a JSON Schema object. Model adapters send it to the model, and the loop checks
    model-authored args against it before any principle or credential is consulted.
    """

    name: str
    capability: str
    description: str
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    risk: RiskClass = "read"
    parameters: dict[str, Any] = field(default_factory=lambda: dict(EMPTY_SCHEMA))

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name, "capability": self.capability,
            "description": self.description, "risk": self.risk, "parameters": self.parameters,
        }


class PermissionDenied(Exception):
    pass


class CredentialRejected(PermissionDenied):
    """The credential presented at execution time does not cover this exact call."""


class InvalidArguments(ValueError):
    pass


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "number": (int, float), "integer": (int,), "boolean": (bool,),
    "object": (dict,), "array": (list,), "null": (type(None),),
}


def _check(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    expected = schema.get("type")
    if expected:
        types = expected if isinstance(expected, list) else [expected]
        ok = any(
            isinstance(value, _JSON_TYPES.get(t, ())) and not (t in ("number", "integer") and isinstance(value, bool))
            for t in types
        )
        if not ok:
            return [f"{path}: expected {'/'.join(types)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} is below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} is above maximum {schema['maximum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: required")
        for key, item in value.items():
            if key in props:
                errors.extend(_check(item, props[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: not allowed")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors.extend(_check(item, schema["items"], f"{path}[{index}]"))
    return errors


def validate_args(tool: Tool, args: Any) -> None:
    """Small JSON Schema subset (type, enum, required, properties, additionalProperties, items, min/max).

    Satya at the input boundary: malformed model output is returned to the model as an observation,
    so the loop doubles as a bounded validate-and-repair cycle.
    """
    if not isinstance(args, dict):
        raise InvalidArguments(f"args must be an object, got {type(args).__name__}")
    errors = _check(args, tool.parameters or EMPTY_SCHEMA, "args")
    if errors:
        raise InvalidArguments("; ".join(errors))


class ToolRegistry:
    """Tool catalog plus the permission gate: every call needs a fresh Citta-anchored credential."""

    def __init__(self, scope_resolver: ScopeResolver | None = None):
        self._tools: dict[str, Tool] = {}
        self.scope_resolver = scope_resolver or ScopeResolver()
        self._spent: set[str] = set()

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise PermissionDenied(f"unknown tool: {name}") from None

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def gate(
        self, tool: Tool, args: dict[str, Any], spec: DeploymentSpec,
        principal: str, channel: str, goal: str, did: str,
    ) -> VerifiableCredential:
        """Visesha-dharma check. Issues an ephemeral OBO credential scoped to this one call."""
        credential = self.scope_resolver.issue(spec, PrincipalRequest(
            principal=principal, channel=channel, goal=goal,
            observation=args, requested_capability=tool.capability,
        ), did)
        if credential is None:
            raise PermissionDenied(
                f"capability '{tool.capability}' or its conditions are outside the deployment scope"
            )
        return credential

    def verify_credential(self, credential: VerifiableCredential, tool: Tool, args: dict[str, Any], did: str) -> None:
        """Enforce what the credential claims: identity-scoped, non-transferable, ephemeral, single-use."""
        if credential.agent_did != did:
            raise CredentialRejected("credential is bound to a different Jiva identity (non-transferable)")
        if credential.capability != tool.capability:
            raise CredentialRejected(f"credential covers '{credential.capability}', not '{tool.capability}'")
        if credential.expires_at is not None and self.scope_resolver.clock() > credential.expires_at:
            raise CredentialRejected("credential expired")
        if credential.call_digest and credential.call_digest != call_digest(tool.capability, args):
            raise CredentialRejected("credential was issued for different arguments")
        if credential.nonce:
            if credential.nonce in self._spent:
                raise CredentialRejected("credential already used")
            self._spent.add(credential.nonce)

    def execute(self, tool: Tool, args: dict[str, Any], credential: VerifiableCredential, did: str) -> dict[str, Any]:
        """Prakriti: run the handler only after the credential is checked against this exact call."""
        self.verify_credential(credential, tool, args, did)
        return tool.handler(dict(args))

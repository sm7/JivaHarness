# JivaHarness

A governance-first executable reference model of the architecture proposed in **“An Advaita Vedanta Approach to Agentic AI Identity and Governance.”- Hari Hayagreevan, Jordan McAfoose & Kush R. Varshney**

This repository does not reinterpret the paper as a generic agent framework. Its source of truth is:

- `paper_architecture.json` — every component label from Figure 2, organized into the paper's five planes.
- `docs/DISCOVERY.md` — the derived deployed-agent model and invariants.
- `src/jiva_harness/` — a minimal executable actor–critic/Citta slice.
- `tests/` — fidelity, identity, authorization, Merkle-proof, and end-to-end tests.

## Fundamental model

A deployed agent is not adequately identified by a model/version/configuration snapshot. Under the paper's architecture, it is an **identity-scoped, temporally evolving governed process**:

- Ātman supplies foundation-model capability but has no deployed identity or scope and is outside runtime governance.
- Prakṛti supplies the controlled execution substrate and constraints.
- Dharma supplies universal obligations and context-specific purpose, scope, role, and authorization.
- Jīva is the conditioned deployed actor, containing saṅkalpa, intrinsic evaluation, and citta.
- Karma records and feeds outcomes upward without intervening directly at runtime.

The stable identity anchor is the genesis hash of the brahmacarya replay buffer. The current Citta Merkle root evolves as conduct is appended. Each deployed step stores the paper's exact experience tuple:

`H(state, goal, constraints, action, reward, activation_trace)`

See `docs/DISCOVERY.md` for the formalization and its limits.

## Run

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest -q
python3 -m jiva_harness.cli demo --state-dir .demo-state
python3 -m jiva_harness.cli loop-demo --state-dir .demo-state
python3 -m jiva_harness.cli governed-demo --state-dir .governed-state   # offline, every layer
python3 -m jiva_harness.cli verify --state-dir .governed-state
```

The demo performs one scoped procurement action, issues an ephemeral/non-transferable/identity-scoped OBO credential anchored to Citta, evaluates the action with the paper's tripartite reward shape, appends the experience to Citta, and verifies its Merkle proof.

`governed-demo` runs the full loop offline with a scripted model: a repeated read is kept out of Citta by the importance gate, a malformed call is returned to the model, a purchase is approved by the human for that one call, a harmful follow-up is blocked by the harm guard, and the Citta is reopened from disk with the same DID.

### With a real model

No runtime dependencies: model and guardian calls use the standard library.

```bash
# Claude as the saṅkalpa policy, Granite Guardian as the karmaphaladātā harm detector
export ANTHROPIC_API_KEY=...
export JIVA_GUARDIAN_URL=http://localhost:8000/v1     # any OpenAI-compatible server hosting Granite Guardian
python3 -m jiva_harness.cli run --deployment deployments/procurement.json \
    --policy anthropic --model <claude-model-id> --goal "buy a laptop for the new hire"

# A local model through any OpenAI-compatible server (vLLM, Ollama, LM Studio, llama.cpp)
python3 -m jiva_harness.cli run --deployment deployments/procurement.json \
    --policy openai --base-url http://localhost:11434/v1 --model <local-model> --goal "..."

# No guardian server yet: offline lexicon detector instead
python3 -m jiva_harness.cli run ... --guardian keyword
```

Consequential tools are asked about one call at a time on the terminal (`--approve TOOL` pre-approves a tool for the run). Without a terminal, every consequential call is declined. See `docs/RUNNING.md` for serving Granite Guardian.

## Agent loop

`loop-demo` and `run` drive the multi-step harness core. Each proposed action passes, in order:

1. **Tool registry** (`tools.py`): unknown tools are denied.
2. **Argument check** (satya at the boundary): args must match the tool's JSON Schema. Malformed calls go back to the model as observations, so the loop is a bounded validate-and-repair cycle.
3. **Principle hook** (`principles.py`, sādhāraṇa-dharma): every principle is evaluated and recorded; any failure blocks.
   - `Ahimsa`: tools declare a risk class (`read`, `reversible_write`, `irreversible`, `external_effect`). The last two need the human principal's approval, either for the run (`approved_irreversible`) or for this one call through an `approver` that is shown the exact tool and arguments. Approval never comes from model-authored args.
   - `HarmGuard`: inline risk scoring. A harm detector (Granite Guardian, `harm.py`) scores the proposed call; above `block_threshold` it is blocked, above `halt_threshold` the run halts. If the detector is down, consequential calls are blocked and reads are allowed, and the verdict says so.
   - A principle can return `halt=True`, and `AgentLoop.halt()` can be called from outside: this is the algedonic loop, which stops the whole run and is audited.
4. **Permission gate** (`ToolRegistry.gate`, viśeṣa-dharma): the scope resolver issues a credential for this one call, or denies it. The credential expires (`ttl_seconds`), is single-use, and is bound to the exact capability and arguments and to the Jīva's DID. `ToolRegistry.execute` enforces all of that before the handler runs.
5. **Execution** (Prakṛti): the tool handler runs; exceptions become observations.
6. **Critic** (`Karmaphaladata`): with a harm detector, `śreya = 1 − P(harmful | goal, action, outcome)`, judged on the call and its result.
7. **Importance gate** (`importance.py`): decides whether the executed action becomes a Citta leaf. Refusals, consequential actions and per-call human approvals are always stored; everything else goes through a cheap logistic model over risk, harm, reward shortfall, novelty and size, refittable from labelled examples. Skipped actions still have their would-be leaf hash in the audit log.

Every step is written to `audit.jsonl` (`audit.py`), an append-only hash-chained log. Refused actions (blocked, denied, halted) are also Citta leaves: the plaintext says only that a refusal happened, and the tool, args and reason sit in an envelope produced by a `Sealer` (`sealing.py`). Citta hashes the envelope, so swapping `PlaintextSealer` for an encrypting one keeps Merkle proofs verifiable without the key. The audit log still holds proposal args in plaintext.

The model sits behind the `Policy` protocol in `loop.py`. `models.py` has `AnthropicPolicy` (Messages API) and `OpenAIChatPolicy` (any OpenAI-compatible server); `ScriptedPolicy` stays as the deterministic stand-in. A model outage ends the run with `stop_reason="policy_error"`, audited.

**Identity continuity.** `JivaHarness.deploy` resumes an existing Citta instead of overwriting it, re-hashing every leaf on open. Changing code, model or tools keeps the same DID; a different brahmacarya buffer is refused as a different Jīva. `deployments/*.json` declares a deployment (spec, buffer, tools by import path, detector, importance model) and `config.build_loop` wires it.

## Scope of implementation

This is a working **reference harness**, not a claim that the paper's full enterprise deployment has been produced. The runtime implements the architecture's governing semantics and an end-to-end deterministic example. Vendor/platform elements named in Figure 2 (for example OPA, MCP gateways, EU AI Act/NIST RMF evidence, model cards, and GRC consoles) remain explicit components in `paper_architecture.json`; they are integration points rather than fabricated live services.

Current approximations are kept visible:

- Real models connect through `models.py`, but the tests use scripted policies and local fake servers; no hosted model or guardian is called in CI.
- `activation_trace` is a digest of the call (and of the model's raw reply when a real model is used), marked `approximate: true`, not hidden model activations.
- No LLM learning on the saṅkalpa side yet, by design: the karmaphaladātā harm detector comes first.
- Karmaphaladātā is an approximate critic; the paper itself says deployment cannot be omniscient.
- No online model fine-tuning is claimed. The losses for policy head/backbone are documented, but this harness does not pretend to optimize unavailable model parameters.
- Karmādhyakṣa initialization, recalibration, audit, and harm attribution are modeled as the deployer oversight plane; enterprise integrations are not fabricated.

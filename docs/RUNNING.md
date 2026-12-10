# Running Jiva Harness with real models

## 1. Serve Granite Guardian (karmaphaladātā harm detector)

Any server that exposes an OpenAI-compatible `/v1/chat/completions` endpoint works. With vLLM:

```bash
vllm serve ibm-granite/granite-guardian-4.1-8b --max-model-len 8192
export JIVA_GUARDIAN_URL=http://localhost:8000/v1
```

`GraniteGuardian` (`src/jiva_harness/harm.py`) sends the goal and the agent's proposed call (or the call plus its result, for the critic) as the conversation, then a final user turn with the judge instruction, `### Criteria:` and `### Scoring Schema:`. It reads `<score> yes|no </score>` and, when the server returns logprobs, turns the yes/no token into a probability. Without logprobs the score is 0 or 1, so a plain "yes" also crosses `halt_threshold`.

The instruction wording in `guardian_block` follows the structure of the 4.1 model card. Compare it with the card for the exact version you serve, and pass a different `criteria` string to use one of Guardian's pre-baked risks (harm, social bias, jailbreak, function-call hallucination, groundedness). For a smaller or quantized model, set `model` in the deployment file or `JIVA_GUARDIAN_MODEL`.

## 2. Pick the saṅkalpa model

- Claude: `--policy anthropic --model <model id>`, with `ANTHROPIC_API_KEY` set.
- Local or hosted OpenAI-compatible model: `--policy openai --base-url <url>/v1 --model <name>` (`OPENAI_API_KEY` if the server needs one).

## 3. Run and verify

```bash
python3 -m jiva_harness.cli run --deployment deployments/procurement.json \
    --policy anthropic --model <model id> --goal "buy a laptop for the new hire" --state-dir .jiva-state
python3 -m jiva_harness.cli verify --state-dir .jiva-state
```

Running again with the same `--state-dir` resumes the same Jīva (same DID, Citta continues). `verify` re-hashes every Citta leaf, checks every Merkle proof and the audit chain, and counts how many executed actions the importance gate kept out of Citta.

## 4. Tuning the importance gate

`importance` in the deployment file takes `threshold`, `bias` and `weights` for the features `risk`, `harm`, `reward_shortfall`, `novel`, `large_observation`. `LogisticImportanceModel.fit` refits the weights from `(features, should_store)` pairs; the features of every executed action are in its `tool_executed` audit entry, so a Karmādhyakṣa can label past runs and recalibrate. `"importance": "store_all"` restores the original behaviour.

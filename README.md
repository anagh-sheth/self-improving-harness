# HarnessLab

HarnessLab tests whether execution traces help an optimizer find better control policies for a fixed coding agent. It proposes typed policy edits, benches them against an incumbent, and freezes finalists before opening the holdout. The same runner supports a local symbolic solver, an LLM solver, or a symbolic solver with an LLM proposer.

## Try it

Run with Python 3.10+ on macOS or Linux. The benchmark runner uses the standard library.

```sh
python -m harnesslab run --backend symbolic --suite streams --adaptive \
  --call-cap 5 --run-dir runs/events-symbolic
python -m unittest discover -s tests -v
```

The event-stream suite has 6 development, 4 validation, and 10 holdout tasks. The holdout covers five families absent from development and validation, including replay deduplication, side routing, and snapshot recovery. Each submission is a bounded AST expression computing the next state for one event. Independent Python oracles score the complete sequence on private streams. For example, two implementations can end at zero after a reset even if one double-counted an earlier replay. The scorer checks both intermediate states.

## Results

### Live Qwen policy search

Qwen2.5-Coder 1.5B proposed policy changes while the symbolic repair solver stayed fixed. Two search seeds, two candidates per arm and seed, and two test repeats produced 40 paired holdout trials per arm. The runtime allowed five solver/planner calls per rollout.

| Search arm | Holdout solved | Solver/planner calls | Proposer tokens |
|---|---:|---:|---:|
| Fixed policy | 9/40 (22.5%) | 148 | 0 |
| Random search | 9/40 (22.5%) | 148 | 0 |
| Scores only | 9/40 (22.5%) | 148 | 2,347 |
| Traces, global-policy search | 9/40 (22.5%) | 148 | 9,393 |
| Traces, adaptive-policy search | **16/40 (40.0%)** | **142** | 9,393 |

Trace-guided search gained 17.5 percentage points over random search, with a descriptive family-cluster bootstrap interval of [2.5, 35.0] percentage points across five families. All four controls selected the same fixed policy. The gain came from one search seed, which selected earlier global replanning. Both winning policies left the state-dependent rule off, so the run provides evidence for trace-guided policy search and leaves the value of state adaptation open. Retaining raw trace detail cost about four times as many proposer tokens as scores-only search.

The structured catalog yielded 12 valid choices in 12 model requests. A separate, exploratory [free-form pilot](results/pilots/qwen-1.5b-freeform-proposals.json) accepted 0 of 7 policy replies and stopped before holdout. The [live report](results/events-llm-proposer/report.json) and journal include the actual model choices, assigned budgets, and paired outcomes.

![Qwen proposer search cost and held-out solve rate by solver budget](results/events-llm-proposer/budget_curve.png)

### Offline symbolic comparison

The following event-stream run used the symbolic solver and rule-based proposer, three search seeds, and two holdout repeats per seed. Each search arm evaluated four candidates per seed under the same five-call rollout cap.

| Policy | Held-out trials solved | Solver and planner calls |
|---|---:|---:|
| Fixed policy | 12/60 (20.0%) | 222 |
| Trace-guided global policy | 12/60 (20.0%) | 222 |
| Trace-guided adaptive policy | 14/60 (23.3%) | 229 |
| Scores-only adaptive search | 15/60 (25.0%) | 229 |
| Random adaptive search | **25/60 (41.7%)** | 210 |

The adaptive trace arm was 18.3 percentage points below random search. The descriptive family-cluster bootstrap interval for that difference was [−38.3, 0.0] percentage points across five families. The earlier [scalar benchmark](results/symbolic/report.json) was a separate symbolic experiment. It found a 10.8-point gain over random search on 120 trials. That gain did not carry over to the new holdout.

![Event-stream solve rates at the same number of solver or planner calls](results/events-symbolic/budget_curve.png)

### Follow a promoted proposal

```sh
python -m harnesslab inspect --run-dir results/events-llm-proposer --method trace
python -m harnesslab trace --run-dir results/events-llm-proposer 0374c9f52ba2216a
```

In round `17/trace/2`, Qwen cited a capped-inventory trace that went from one passing public assertion to zero after four edits. It selected `replan_after=1`, down from 2. The change went from three to six development tasks solved while reducing solver/planner calls from 20 to 18. It survived validation and solved 7 more of the 20 paired held-out trials for that search seed. The other seed retained the baseline.

### Local LLM development pilots

Qwen2.5-Coder 0.5B solved 0 of 6 development streams and Qwen2.5-Coder 1.5B solved 1 of 6. These were separate probes with different prompt and request settings. They establish a working model path and low baseline solve rates in this setup. Neither solver was used to make a held-out claim. The [0.5B report](results/pilots/qwen-0.5b-events-dev.json) and [1.5B report](results/pilots/qwen-1.5b-events-dev.json) include request budgets and observed tokens.

## Run with an LLM

Point the runner to a compatible Chat Completions endpoint. For a hosted server or an authenticated local server, set `HARNESSLAB_API_KEY` outside the repository. Use a versioned model ID recognized by the endpoint.

```sh
# Development-only pilot
python -m harnesslab run --backend endpoint --suite streams --adaptive --pilot \
  --seeds 17 --base-url http://127.0.0.1:8000/v1 --solver "$SOLVER_MODEL" \
  --json-mode --seed-requests --max-completion-tokens 100 --call-cap 4 \
  --token-ceiling 3500 --run-dir runs/model-dev

# LLM proposer evaluation with the symbolic solver held fixed
python -m harnesslab run --backend hybrid --suite streams --adaptive --budget 2 \
  --seeds 17 31 --base-url http://127.0.0.1:8000/v1 --proposer "$PROPOSER_MODEL" \
  --proposal-catalog --json-mode --seed-requests --max-completion-tokens 128 \
  --call-cap 5 --run-dir runs/model-proposer
```

The optional proposal catalog exposes the same bounded set of policy edits to each arm at an identical search state. It uses a structured-output schema enumerating admissible candidate and evidence IDs. The selected ID is resolved to the saved policy diff and journal trace. This is useful with small local models that confuse editing an agent's attempted answer with changing the agent's policy.

To reproduce the local endpoint, serve the [Qwen2.5-Coder 1.5B Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/blob/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf) with [llama.cpp build b13002](https://github.com/ggml-org/llama.cpp/releases/tag/b13002). The measured run used CPU inference with three server slots and requested generation seeds. The model file SHA-256 was `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046`.

For a full LLM solver study, use the first command with a new run directory, omit `--pilot` and set the desired search seeds and candidate budget. Add `--seed-requests` on endpoints that support seeded sampling. `--json-mode` requests a JSON object. The model still has to meet the typed reply contract. `--token-ceiling` requires provider token usage and discards the first reply that would go over the cap. That reply can still be billed. `--call-cap` is enforced before issuing requests. Proposer tokens are tracked separately because the proposer runs only during search.

## Experiment design

- **Common comparisons.** The trace and scores arms use the same proposer and policy space. Only the trace arm receives compact examples of failed executions. Random search draws edits from the same local neighborhood. A separate trace-guided global arm disables the state-dependent field to measure its added value. A strong fixed policy uses full feedback and four allowed edits.
- **Conditional control.** The optimizer can change retry count, context history, and exact-match replanning, or allow the rollout to expand feedback, replan, or stop after two failed edits without improved public score. The planner is skipped when the remaining call budget cannot cover a subsequent edit.
- **Frozen and paired evaluation.** Development scores govern promotion. Validation selects among the baseline and two best development candidates. The journal records the chosen policies before any test run. Holdout comparisons share task and trial seeds. Confidence intervals resample tasks or task families while retaining their repeats.
- **Cost accounting.** The chart counts successful completions that fit a common budget on the recorded trajectories. Running a policy from scratch at a different cap can change its decisions. Calls in symbolic mode count solver and planner interactions. Expanded AST search can use more CPU per call. The report includes unique executed rollouts and per-arm counterfactual costs for shared evaluations.

Each run directory holds a SQLite journal and JSON report. The journal records source and corpus hashes, model identifiers, policy lineage, and execution traces. Rerun the same command after interruption to reuse completed rollouts. Use a new directory when changing source, data, or model settings.

To regenerate the figure with Matplotlib:

```sh
python scripts/plot_benchmark.py results/events-symbolic/report.json budget_curve.png
```

## Research references

- [Meta-Harness — trace-informed search over harness code](https://arxiv.org/abs/2603.28052)
- [GEPA — reflective optimization with execution trajectories](https://arxiv.org/abs/2507.19457)
- [Adaptive-GEPA — adapting the harness to heterogeneous requests](https://arxiv.org/abs/2609.38762)

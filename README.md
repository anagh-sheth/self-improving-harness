# HarnessLab

HarnessLab searches over the control flow of a coding agent while keeping the solver fixed. An outer loop inspects execution traces and proposes changes to retry, replanning, and feedback policies. The experiment tests whether the trace-informed proposer finds better policies than a scores-only proposer or random search under the same candidate evaluation budget.

The workload is numerical repair: tick and lot rounding, bounded inventory and fixed-point transformations, circular counters, and related data kernels. The solver edits one bounded integer expression per task. Public assertions guide repair. A separate scorer checks candidates against domain corners and deterministic interior samples.

## Run it

Python 3.10+ on macOS or Linux. The offline modes use only the standard library.

```sh
python -m harnesslab run --backend symbolic --run-dir runs/symbolic
python -m harnesslab inspect --run-dir runs/symbolic --method trace
python -m harnesslab trace --run-dir runs/symbolic TRACE_ID
python -m unittest discover -s tests -v
```

Use an evidence ID printed by `inspect` in place of `TRACE_ID`. The bundled [experiment report](results/symbolic/report.json) and journal under `results/symbolic/` can also be inspected directly.

- **Symbolic** runs a CPU-only solver that enumerates AST mutations and ranks them against public observations. Its trace-aware proposer follows rules based on repeated failures and available context. Both receive the task or search payload through the same interface used by the model backend. The solver receives no reference expressions or private test cases.
- **Endpoint** uses an OpenAI-compatible Chat Completions endpoint for both the task solver and policy proposer. The solver model stays fixed within a run. The proposer can use the same or a different model.
- **Fixture** uses scripted replies and authored answers to exercise orchestration. Reports mark these results as synthetic.

For a small live integration run, point to a compatible local server or provide `HARNESSLAB_API_KEY` in your shell for a hosted server. Set `SOLVER_MODEL` to a versioned model identifier recognized by the endpoint.

```sh
python -m harnesslab run --backend endpoint \
  --base-url http://127.0.0.1:8000/v1 --solver "$SOLVER_MODEL" \
  --run-dir runs/endpoint-smoke --budget 1 --seeds 17 --test-trials 1
```

Use a fresh directory and the default budget, three search seeds, and two test trials for a run comparable to the bundled study. The endpoint must accept `max_completion_tokens` and return text in `choices[0].message.content`. The solver and proposer expect JSON objects. Use `--seed-requests` if the endpoint supports the optional seed field. Omitted token usage stays unknown. Hosted runs issue multiple requests per rollout.

## How the experiment works

1. **Evaluate the fixed starting policy.** The inner loop makes bounded edits, tests them against public examples, and may ask for a separate plan if failure signatures repeat. The policy controls replanning, edit budget, test feedback format, and history length. The four fields define 54 configurations.
2. **Run three independent searches.** The trace and scores arms use the same proposer interface. Only the trace arm receives example trajectories. The random arm samples policy edits around its incumbent. Every arm evaluates four distinct candidates per seed by default. Invalid or duplicate proposals consume a proposer call and use a logged random fallback so they still fill the same evaluation slot.
3. **Promote on development data, select on validation data.** Compare policies by tasks solved, breaking ties with fewer solver/planner calls. The baseline and the two highest-ranked development candidates advance to validation per arm and seed. The selected policy for each arm and seed is committed together before any test rollout starts.
4. **Compare on paired holdout trials.** Evaluate each frozen policy on the same task and trial seeds. Compute paired pass-rate differences and bootstrap by task, keeping repeated trials together. Report solver/planner calls, usage when available, and proposal costs separately. Identical policies can share validation and holdout evaluations. The report distinguishes per-arm figures from unique executions.

The checked-in suite has **12 development, 8 validation, and 20 test tasks**. The splits contain new task instances within recurring families. They measure transfer to new kernels in this benchmark. The reference expressions live alongside the harness for reproducibility. They are hidden from model payloads. Model submissions are parsed and interpreted by an allowlisted AST evaluator with bounds on expression length, node count, and integer magnitude. There is no shell tool.

## Offline results

Four candidate evaluations per arm and search seed. Three seeds and two trial repeats give 120 held-out trials per arm across 20 task clusters.

| Policy | Held-out trials solved | Solver and planner calls | Calls per solve |
|---|---:|---:|---:|
| Fixed baseline | 59/120 (49.2%) | 326 | 5.53 |
| Scores-only search | 63/120 (52.5%) | 331 | 5.25 |
| Random search | 72/120 (60.0%) | 362 | 5.03 |
| Trace-informed search | 85/120 (70.8%) | 376 | 4.42 |

Trace-informed search was **+21.7 percentage points** versus the fixed policy, **+18.3** versus scores-only, and **+10.8** versus random. The task-cluster bootstrap interval versus random was **[+3.3, +19.2] percentage points**. The interval is descriptive and conditional on this benchmark and the selected policies. The trace policy used more calls in total and fewer per solved task. Solver call count measures interactions. It does not capture the additional CPU work of expanded AST search during replanning.

For seed 17, the first trace-driven promotion moved replanning from the second consecutive matching failure to the first. The next promotion exposed passing as well as failing public assertions. The second change preserved development pass count while using fewer calls. The run journal holds the exact evidence for both changes. The results above measure **the symbolic solver and rule-based proposer**. The hosted-model integration is covered by HTTP contract tests and has no measured LLM benchmark result attached.

## Run artifacts

A run directory contains a SQLite journal and a JSON report. The journal stores a manifest with hashes of the harness source and benchmark, proposal lineage, rollout traces, and frozen policy selections. Run the exact command again after an interruption to reuse completed rollouts. A partially completed rollout can be repeated. The OS lock ensures one coordinator owns each run directory. The report includes provider model identifiers and fingerprints when returned.

To add tasks, define a bounded input domain, a faulty starter expression, an independently checked reference, and public counterexamples in `harnesslab/tasks.py`. Use a new experiment directory when the code, corpus, or experiment settings change.

## Research references

- [Meta-Harness — trace-informed search over harness code](https://arxiv.org/abs/2603.28052)
- [GEPA — reflective optimization with execution trajectories](https://arxiv.org/abs/2507.19457)

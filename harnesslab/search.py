"""Budget-matched search, finalist selection, and frozen holdout evaluation."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import random

from .metrics import paired_pass_delta, summarize
from .model import PROPOSER
from .policy import CHOICES, Policy, policy_space
from .runner import digest, rollout

METHODS = ("trace", "scores", "random")


def rollout_seed(search_seed, trial, task):
    return int(digest([search_seed, trial, task])[:7], 16)


class Experiment:
    def __init__(self, tasks, solver, proposer, journal, config):
        self.tasks = tasks
        self.solver = solver
        self.proposer = proposer
        self.journal = journal
        self.config = config

    def evaluate(self, scope, split, policy, search_seed, trials):
        if split == "test" and self.journal.get("freeze", "selection") is None:
            raise RuntimeError("test evaluation requires a frozen selection")
        jobs = []
        for task in self.tasks:
            if task.split != split:
                continue
            for trial in range(trials):
                seed = rollout_seed(search_seed, trial, task.id)
                key = f"{scope}/{split}/{task.id}/{trial}"
                jobs.append((key, task, seed))

        results = {}
        with ThreadPoolExecutor(max_workers=self.config["workers"]) as executor:
            pending = {}
            for key, task, seed in jobs:
                cached = self.journal.get("rollout", key)
                if cached is not None:
                    if cached["policy"] != asdict(policy) or cached["seed"] != seed:
                        raise ValueError(f"rollout checkpoint mismatch: {key}")
                    results[key] = cached
                else:
                    future = executor.submit(rollout, task, policy, self.solver, seed)
                    pending[future] = key
            errors = []
            for future in as_completed(pending):
                key = pending[future]
                try:
                    outcome = future.result()
                except Exception as exc:
                    errors.append(exc)
                    continue
                self.journal.put("rollout", key, outcome)
                results[key] = outcome
            if errors:
                raise errors[0]
        return [results[key] for key, _, _ in jobs]

    def proposal(self, method, seed, slot, incumbent, rows, evaluated):
        key = f"{seed}/{method}/{slot}"
        recorded = self.journal.get("proposal", key)
        if recorded is not None:
            return recorded

        neighbors = [
            policy for policy in policy_space()
            if policy not in evaluated
            and sum(x != y for x, y in zip(asdict(policy).values(), asdict(incumbent).values())) <= 2
        ]
        if not neighbors:
            # Both adaptive arms and random search follow the same expansion rule.
            neighbors = [policy for policy in policy_space() if policy not in evaluated]
        rng = random.Random(rollout_seed(seed, slot, method + "/proposal"))
        decision = {
            "candidate": asdict(rng.choice(neighbors)), "source": "random",
            "hypothesis": None, "evidence": [], "tokens": None, "called": False,
            "parent": digest(asdict(incumbent))[:12],
        }
        if method != "random":
            traces = representative_traces(rows) if method == "trace" else []
            payload = {
                "incumbent": asdict(incumbent), "scores": summarize(rows),
                "evaluated": [asdict(policy) for policy in evaluated], "choices": CHOICES,
                "traces": traces,
            }
            reply = self.proposer.call(PROPOSER, payload, rollout_seed(seed, slot, "proposer"))
            decision.update(called=True, tokens=reply.tokens, model=reply.model, fingerprint=reply.fingerprint)
            try:
                candidate = incumbent.patch(reply.data.get("edits"))
                evidence = reply.data.get("evidence")
                hypothesis = reply.data.get("hypothesis")
                if candidate not in neighbors:
                    raise ValueError("candidate already evaluated")
                if not isinstance(hypothesis, str) or not hypothesis.strip() or len(hypothesis) > 1000:
                    raise ValueError("invalid hypothesis")
                ids = {trace["id"] for trace in traces}
                if (not isinstance(evidence, list) or len(evidence) > len(ids)
                        or any(not isinstance(item, str) or item not in ids for item in evidence)
                        or (ids and not evidence)):
                    raise ValueError("invalid trace citations")
                decision.update(candidate=asdict(candidate), source="proposer", hypothesis=hypothesis,
                                evidence=evidence)
            except ValueError as exc:
                decision.update(source="random_fallback", fallback_reason=str(exc))
        self.journal.put("proposal", key, decision)
        return decision

    def search(self, method, seed, baseline):
        baseline_rows = self.evaluate(f"{seed}/baseline", "dev", baseline, seed, self.config["dev_trials"])
        archive = {baseline: baseline_rows}
        incumbent, rows = baseline, baseline_rows
        for slot in range(1, self.config["budget"] + 1):
            decision = self.proposal(method, seed, slot, incumbent, rows, list(archive))
            candidate = Policy(**decision["candidate"])
            outcome = self.evaluate(f"{seed}/{method}/{slot}", "dev", candidate, seed, self.config["dev_trials"])
            archive[candidate] = outcome
            promoted = rank(outcome) > rank(rows)
            before = summarize(rows)
            if promoted:
                incumbent, rows = candidate, outcome
            key = f"{seed}/{method}/{slot}"
            if self.journal.get("decision", key) is None:
                self.journal.put("decision", key, decision | {
                    "promoted": promoted, "incumbent_dev": before, "candidate_dev": summarize(outcome)
                })
        # Validation sees only the baseline and the two best distinct dev candidates.
        finalists = sorted((p for p in archive if p != baseline), key=lambda p: rank(archive[p]), reverse=True)[:2]
        finalists.insert(0, baseline)
        validation = [
            self.evaluate(f"{seed}/validation/{digest(asdict(policy))}", "validation",
                          policy, seed, self.config["dev_trials"])
            for policy in finalists
        ]
        winner = max(range(len(finalists)), key=lambda index: rank(validation[index]))
        return {
            "policy": asdict(finalists[winner]),
            "finalists": [{"policy": asdict(policy), "validation": summarize(outcome)}
                          for policy, outcome in zip(finalists, validation)],
        }

    def run(self):
        baseline = Policy()
        frozen = self.journal.get("freeze", "selection")
        if frozen is None:
            frozen = {
                str(seed): {method: self.search(method, seed, baseline) for method in METHODS}
                for seed in self.config["seeds"]
            }
            self.journal.put("freeze", "selection", frozen)

        test = {method: [] for method in ("baseline", *METHODS)}
        for seed in self.config["seeds"]:
            choices = {"baseline": asdict(baseline)}
            choices.update({method: selection["policy"] for method, selection in frozen[str(seed)].items()})
            for method, policy in choices.items():
                # Different arms share the same trial seeds and reuse identical policy rollouts.
                scope = f"{seed}/holdout/{digest(policy)}"
                test[method].extend(self.evaluate(scope, "test", Policy(**policy), seed, self.config["test_trials"]))
        return {
            "frozen_selection": frozen,
            "test": {method: summarize(rows) for method, rows in test.items()},
            "test_outcomes": {
                method: [{key: row[key] for key in ("task", "seed", "passed")} for row in rows]
                for method, rows in test.items()
            },
            "paired_pass_rate": {
                f"trace_minus_{control}": paired_pass_delta(test["trace"], test[control])
                for control in ("baseline", "scores", "random")
            },
            "optimization_cost": self.optimization_cost(),
            "recorded_evaluations": self.recorded_evaluations(),
            "decisions": [value | {"key": key} for key, value in self.journal.rows("decision")],
        }

    def recorded_evaluations(self):
        """Count actual journaled rollouts once, including shared evaluations."""
        groups = {phase: [] for phase in ("baseline_dev", "search_dev", "validation", "test")}
        for key, row in self.journal.rows("rollout"):
            stage = key.split("/")[1]
            phase = {"baseline": "baseline_dev", "validation": "validation", "holdout": "test"}.get(
                stage, "search_dev"
            )
            groups[phase].append(row)
        return {
            phase: summarize(rows) | {
                "model_revisions": sorted({
                    (call["model"], call["fingerprint"] or "")
                    for row in rows for call in row["calls"]
                }),
            }
            for phase, rows in groups.items()
        }

    def optimization_cost(self):
        records = self.journal.rows("proposal")
        attempts = self.journal.rows("rollout")
        result = {}
        for method in METHODS:
            proposals = [item for key, item in records if key.split("/")[1] == method]
            calls = [item for item in proposals if item["called"]]
            trial_rows = [item for key, item in attempts if key.split("/")[1] == method]
            tokens = [item["tokens"] for item in calls]
            result[method] = {
                "candidate_evaluations": len(proposals),
                "candidate_dev_rollouts": summarize(trial_rows),
                "proposer_calls": len(calls),
                "proposer_tokens": None if None in tokens else sum(tokens),
                "fallbacks": sum(item["source"] == "random_fallback" for item in proposals),
            }
        return result


def rank(rows):
    # Use model-call count as a consistent secondary metric across all providers.
    return sum(row["passed"] for row in rows), -sum(len(row["calls"]) for row in rows)


def representative_traces(rows, limit=3):
    ranked = sorted(rows, key=lambda row: (row["passed"], -len(row["calls"]), row["task"], row["seed"]))
    return [{
        "id": trace_id(row),
        "task": row["task"], "task_passed": row["passed"], "steps": row["trace"][:5],
    } for row in ranked[:limit]]


def trace_id(row):
    return digest([row["task"], row["seed"], row["policy"], row["trace"]])[:16]

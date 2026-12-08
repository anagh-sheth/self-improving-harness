"""Task-level scoring and paired bootstrap intervals, conditional on selected policies."""

from collections import defaultdict
import random
from statistics import mean


def summarize(rows):
    n = len(rows)
    passes = sum(row["passed"] for row in rows)
    calls = [call for row in rows for call in row["calls"]]
    unknown = sum(call["tokens"] is None for call in calls)
    tokens = None if unknown else sum(call["tokens"] for call in calls)
    return {
        "trials": n, "solved": passes, "pass_rate": passes / n,
        "model_calls": len(calls), "tokens": tokens, "calls_missing_usage": unknown,
        "total_rollout_seconds": round(sum(row["seconds"] for row in rows), 6),
        "tokens_per_solved": tokens / passes if tokens is not None and passes else None,
        "calls_per_solved": len(calls) / passes if passes else None,
    }


def paired_pass_delta(treatment, control, draws=3000):
    def index(rows):
        return {(row["task"], row["seed"]): row["passed"] for row in rows}

    left, right = index(treatment), index(control)
    if not left or left.keys() != right.keys() or len(left) != len(treatment) or len(right) != len(control):
        raise ValueError("paired outcomes require identical, unique task and seed keys")
    grouped = defaultdict(list)
    for task, seed in sorted(left):
        grouped[task].append(int(left[task, seed]) - int(right[task, seed]))
    task_deltas = [mean(deltas) for deltas in grouped.values()]
    rng = random.Random(2026)
    samples = sorted(mean(rng.choices(task_deltas, k=len(task_deltas))) for _ in range(draws))
    return {
        "delta": mean(task_deltas),
        "interval_95": [samples[int(draws * .025)], samples[int(draws * .975)]],
        "task_clusters": len(task_deltas),
        "per_task_delta": dict(zip(grouped, task_deltas)),
    }

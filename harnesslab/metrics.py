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


def paired_pass_delta(treatment, control, draws=3000, cluster_key="task"):
    def index(rows):
        return {(row["task"], row["seed"]): row["passed"] for row in rows}

    left, right = index(treatment), index(control)
    if not left or left.keys() != right.keys() or len(left) != len(treatment) or len(right) != len(control):
        raise ValueError("paired outcomes require identical, unique task and seed keys")
    clusters = {row["task"]: row[cluster_key] for row in treatment}
    grouped = defaultdict(list)
    for task, seed in sorted(left):
        grouped[clusters[task]].append(int(left[task, seed]) - int(right[task, seed]))
    task_deltas = [mean(deltas) for deltas in grouped.values()]
    rng = random.Random(2026)
    samples = sorted(mean(rng.choices(task_deltas, k=len(task_deltas))) for _ in range(draws))
    return {
        "delta": mean(task_deltas),
        "interval_95": [samples[int(draws * .025)], samples[int(draws * .975)]],
        f"{cluster_key}_clusters": len(task_deltas),
        f"per_{cluster_key}_delta": dict(zip(grouped, task_deltas)),
    }


def budget_curve(arms, call_cap=None, token_ceiling=None):
    """Solve rate by the last affordable complete reply on frozen trajectories."""
    if token_ceiling is not None:
        unit = "tokens"
        max_cost = token_ceiling
        step = max(1, (max_cost + 11) // 12)

        def cost(row):
            return sum(call["tokens"] for call in row["calls"])
    else:
        unit = "calls"
        max_cost = call_cap or max(len(row["calls"]) for rows in arms.values() for row in rows)
        step = 1

        def cost(row):
            return len(row["calls"])
    thresholds = sorted(set(range(0, max_cost, step)) | {max_cost})
    return {
        "unit": unit,
        "thresholds": thresholds,
        "solve_rates": {
            method: [
                sum(row["passed"] and cost(row) <= limit for row in rows) / len(rows)
                for limit in thresholds
            ]
            for method, rows in arms.items()
        },
    }

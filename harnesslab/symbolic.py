"""Offline CPU baseline that repairs expressions using public counterexamples."""

import ast
from functools import lru_cache
import random

from .expression import ExpressionError, compile_expression
from .model import PLANNER, PROPOSER, Reply
from .stream import fold


@lru_cache(maxsize=512)
def mutations(source, names, positive, selectors, wide):
    """Enumerate one AST edit, with a larger rewrite vocabulary after replanning."""
    root = ast.parse(source, mode="eval")
    found = {}

    def rewrite(node, is_branch):
        text = ast.unparse(node)
        formulas = [(f"max(0, {text})", 1), (f"min(0, {text})", 1),
                    (f"-({text})", 1), (f"({text})+1", 1), (f"({text})-1", 1)]
        if isinstance(node, ast.BinOp):
            left, right = ast.unparse(node.left), ast.unparse(node.right)
            if isinstance(node.op, ast.FloorDiv):
                formulas.extend([
                    (f"-(-({left}) // ({right}))", 1),
                    (f"({text}) if ({left}) >= 0 else -(-({left}) // ({right}))", 2),
                    (f"(2*({left})+({right})) // (2*({right}))", 2),
                ])
            if isinstance(node.op, ast.Mod):
                formulas.append((f"({text}) if ({left}) >= 0 else -(-({left}) % ({right}))", 2))
            for operation in ("+", "-", "*", "//", "%"):
                formulas.append((f"({left}) {operation} ({right})", 1))
        if wide:
            formulas.extend((f"({text}) % {name}", 2) for name in positive)
            for name in names:
                formulas.extend([
                    (f"min({text}, {name})", 2), (f"max({text}, {name})", 2),
                    (f"max(-{name}, {text})", 2), (f"({text}) + {name}", 3),
                    (f"({text}) - {name}", 3),
                ])
            if node is root.body or is_branch:
                for name, levels in selectors:
                    for level in levels:
                        for fallback in ("0", *names):
                            for condition in ("==", "!="):
                                formulas.append((f"({text}) if {name} {condition} {level} else {fallback}", 3))
            if node is root.body:
                for left in names:
                    for right in (*names, "0"):
                        if left == right:
                            continue
                        for fallback in ("-1", "0", *names):
                            formulas.append((f"({text}) if {left} >= {right} else {fallback}", 3))
        return formulas

    def walk(parent, field):
        child = getattr(parent, field)
        for field_name in ("left", "right", "operand", "body", "orelse"):
            if hasattr(child, field_name):
                walk(child, field_name)
        for formula, cost in rewrite(child, isinstance(parent, ast.IfExp)):
            setattr(parent, field, ast.parse(formula, mode="eval").body)
            rewritten = ast.unparse(root.body)
            setattr(parent, field, child)
            if rewritten != source and len(rewritten) <= 512:
                found[rewritten] = min(found.get(rewritten, cost), cost)

    walk(root, "body")
    return tuple(sorted(found.items()))


def best_edit(payload, seed):
    starter = payload["starter"]
    attempts = payload.get("attempts", [])
    if not attempts:
        return starter
    stream = payload.get("input_format") == "event-stream"
    names = tuple(payload["inputs"])
    positive = tuple(name for name, (low, _) in payload["inputs"].items() if low > 0)
    selectors = tuple((name, tuple(range(low, high + 1)))
                      for name, (low, high) in payload["inputs"].items() if high - low <= 3)
    observations = {}
    attempted = set()
    for attempt in attempts:
        attempted.add(attempt["expression"])
        for case in attempt["public"].get("cases", []):
            if stream:
                key = (case["inputs"]["initial"], tuple(tuple(event) for event in case["inputs"]["events"]))
            else:
                key = tuple(case["inputs"][name] for name in names)
            observations[key] = case["expected"]
    wide = bool(payload.get("plan"))
    anchor = attempts[-1]["expression"] or starter
    candidates = dict(mutations(starter, names, positive, selectors, wide))
    if wide and anchor != starter:
        for expression, cost in mutations(anchor, names, positive, selectors, wide):
            candidates.setdefault(expression, cost + 1)
    if stream:
        cases = [({"initial": initial, "events": events}, expected)
                 for (initial, events), expected in observations.items()]
    else:
        cases = [(dict(zip(names, inputs)), expected) for inputs, expected in observations.items()]
    rng = random.Random(seed)
    best, best_score = starter, (-1, 0, 0, 0.0)
    for expression, cost in candidates.items():
        if expression in attempted:
            continue
        try:
            evaluate = compile_expression(expression, names)
        except ExpressionError:
            continue
        hits, partial = 0, 0
        for inputs, expected in cases:
            try:
                actual = fold(evaluate, inputs) if stream else evaluate(inputs)
                hits += actual == expected
                if stream:
                    partial += sum(observed == target for observed, target in zip(actual, expected))
            except ExpressionError:
                continue
        score = (hits, partial, -cost, rng.random())
        if score > best_score:
            best, best_score = expression, score
    return best


def propose(payload):
    incumbent = payload["incumbent"]
    traces = payload["traces"]
    failed = [trace for trace in traces if not trace["task_passed"]]
    repeated = []
    for trace in failed:
        feedback = [(event["passed"], event["counterexample"], event["error"])
                    for event in trace["steps"] if event["kind"] == "edit"]
        if any(left == right for left, right in zip(feedback, feedback[1:])):
            repeated.append(trace)
    priorities = []
    if repeated and "on_stall" in payload["choices"]:
        priorities.append(("on_stall", "replan", "A plateau warrants full assertions and a separate plan.", repeated))
    if repeated:
        priorities.append(("replan_after", 1, "Repeated public failures justify replanning earlier.", repeated))
    if failed:
        priorities.append(("feedback", "full", "Passing public cases can help preserve behavior during repairs.", failed))
    priorities.extend([
        ("max_edits", 4, "Allocate more edit attempts to improve development pass rate.", traces),
        ("retain_attempts", 1, "Reduce the amount of prior context given to the solver.", traces),
        ("feedback", "counterexamples", "Focus debugging context on failing public cases.", traces),
        ("replan_after", 2, "Wait for a repeated outcome before spending a planning call.", traces),
    ])
    for field, value, hypothesis, evidence in priorities:
        if field not in payload["choices"]:
            continue
        edits = {field: value}
        if (incumbent | edits) not in payload["evaluated"]:
            return {"edits": edits, "hypothesis": hypothesis,
                    "evidence": [trace["id"] for trace in evidence[:1]]}
    return {}


class Symbolic:
    model = "symbolic-v1"

    def call(self, instruction, payload, seed):
        if instruction == PLANNER:
            data = {"plan": "Try expanded rewrites around the current expression and keep public cases passing."}
        elif instruction == PROPOSER:
            data = propose(payload)
        else:
            data = {"expression": best_edit(payload, seed)}
        return Reply(data, None, self.model)

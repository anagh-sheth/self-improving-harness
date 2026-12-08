"""Inner loop: run public assertions, optionally replan, then score privately."""

from dataclasses import asdict
from hashlib import sha256
import json
from time import monotonic

from .expression import ExpressionError, compile_expression
from .model import PLANNER, SOLVER


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def public_feedback(task, expression):
    try:
        evaluate = compile_expression(expression, task.names)
    except ExpressionError as exc:
        return {"error": str(exc), "passed": 0, "total": len(task.public), "cases": []}
    cases = []
    for inputs, expected in task.examples():
        try:
            actual = evaluate(inputs)
        except ExpressionError as exc:
            actual = str(exc)
        cases.append({"inputs": inputs, "expected": expected, "actual": actual})
    return {
        "passed": sum(case["actual"] == case["expected"] for case in cases),
        "total": len(cases),
        "cases": cases,
    }


def format_feedback(feedback, style):
    summary = {key: feedback[key] for key in ("passed", "total")}
    if "error" in feedback:
        summary["error"] = feedback["error"]
    if style == "full":
        summary["cases"] = feedback["cases"]
    if style == "counterexamples":
        summary["cases"] = [
            case for case in feedback["cases"] if case["expected"] != case["actual"]
        ][:2]
    return summary


def private_score(task, expression):
    private = task.private_cases()
    try:
        evaluate = compile_expression(expression, task.names)
    except ExpressionError:
        return False, 0, len(private)
    reference = compile_expression(task.reference, task.names)
    hits = 0
    for row in private:
        inputs = dict(zip(task.names, row))
        try:
            hits += evaluate(inputs) == reference(inputs)
        except ExpressionError:
            continue
    return hits == len(private), hits, len(private)


def rollout(task, policy, model, seed):
    start = monotonic()
    expression = task.starter
    descriptor = {
        "task": task.id, "requirement": task.requirement,
        "inputs": dict(zip(task.names, task.domains)), "starter": task.starter,
    }
    trace, history, calls = [], [], []

    def call(instruction, payload, kind):
        reply = model.call(instruction, payload, seed + len(calls))
        calls.append({"kind": kind, "tokens": reply.tokens, "model": reply.model,
                      "fingerprint": reply.fingerprint})
        return reply.data

    repeats, previous, plan = 0, None, None
    for _ in range(policy.max_edits):
        payload = descriptor | {"attempts": history[-policy.retain_attempts:]}
        if plan:
            payload["plan"] = plan
        result = call(SOLVER, payload, "edit")
        expression = result.get("expression")
        if not isinstance(expression, str) or len(expression) > 512:
            expression = None
        feedback = public_feedback(task, expression)
        trace.append({"kind": "edit", "expression": expression,
                      "public": feedback})
        history.append({"expression": expression, "public": format_feedback(feedback, policy.feedback)})
        if feedback["passed"] == feedback["total"]:
            break
        failure = {
            "cases": [case for case in feedback["cases"] if case["actual"] != case["expected"]],
            "error": feedback.get("error"),
        }
        signature = digest(failure)
        repeats = repeats + 1 if signature == previous else 1
        previous = signature
        if policy.replan_after and repeats >= policy.replan_after and len(history) < policy.max_edits:
            response = call(PLANNER, descriptor | {"attempts": history[-policy.retain_attempts:]}, "replan")
            proposal = response.get("plan")
            plan = proposal[:1200] if isinstance(proposal, str) else None
            trace.append({"kind": "replan", "plan": plan})
            repeats, previous = 0, None

    passed, hits, total = private_score(task, expression)
    passed = passed and feedback["passed"] == feedback["total"]
    return {
        "task": task.id, "seed": seed, "policy": asdict(policy), "passed": passed,
        "private_hits": hits, "private_total": total, "calls": calls, "trace": trace,
        "seconds": round(monotonic() - start, 6),
    }

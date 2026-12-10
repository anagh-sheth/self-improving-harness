"""Inner loop: run public assertions, optionally replan, then score privately."""

from dataclasses import asdict
from hashlib import sha256
import json
from time import monotonic

from .expression import ExpressionError, compile_expression
from .model import ModelError, PLANNER, SOLVER


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compile_task(task, expression):
    if hasattr(task, "compile"):
        return task.compile(expression)
    return compile_expression(expression, task.names)


def public_feedback(task, expression):
    try:
        evaluate = compile_task(task, expression)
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
    if hasattr(task, "private_examples"):
        private = task.private_examples()
    else:
        reference = compile_expression(task.reference, task.names)
        inputs = [dict(zip(task.names, row)) for row in task.private_cases()]
        private = [(item, reference(item)) for item in inputs]
    try:
        evaluate = compile_task(task, expression)
    except ExpressionError:
        return False, 0, len(private)
    hits = 0
    for inputs, expected in private:
        try:
            hits += evaluate(inputs) == expected
        except ExpressionError:
            continue
    return hits == len(private), hits, len(private)


def rollout(task, policy, model, seed, call_cap=None, token_ceiling=None):
    start = monotonic()
    expression = task.starter
    descriptor = {
        "task": task.id, "requirement": task.requirement,
        "inputs": dict(zip(task.names, task.domains)), "starter": task.starter,
    }
    if hasattr(task, "private_examples"):
        descriptor["input_format"] = "event-stream"
        descriptor["contract"] = (
            "Return an expression computing the next state for one event. The evaluator applies it "
            "to every event in arrival order and compares the sequence of outputs. Each event is "
            "[value, limit, kind, fresh]. The first state equals initial. The fresh field is 1 for "
            "new events and 0 for stale/replayed events."
        )
    if getattr(model, "show_examples", False):
        inputs, expected = task.examples()[0]
        descriptor["public_example"] = {"inputs": inputs, "expected": expected}
    trace, history, calls = [], [], []
    tokens = 0
    stop_reason = "edit_limit"

    def call(instruction, payload, kind):
        nonlocal tokens, stop_reason
        if call_cap is not None and len(calls) >= call_cap:
            stop_reason = "call_cap"
            return None
        reply = model.call(instruction, payload, seed + len(calls))
        calls.append({"kind": kind, "tokens": reply.tokens, "model": reply.model,
                      "fingerprint": reply.fingerprint})
        if token_ceiling is not None:
            if reply.tokens is None:
                raise ModelError("token ceiling requires total_tokens on every solver response")
            tokens += reply.tokens
            if tokens > token_ceiling:
                stop_reason = "token_ceiling"
                trace.append({"kind": "budget", "attempt": kind, "tokens": tokens})
                return None
        return reply.data

    repeats, previous, plan = 0, None, None
    previous_score, no_progress = 0, 0
    for _ in range(policy.max_edits):
        payload = descriptor | {"attempts": history[-policy.retain_attempts:]}
        if plan:
            payload["plan"] = plan
        result = call(SOLVER, payload, "edit")
        if result is None:
            break
        expression = result.get("expression")
        if not isinstance(expression, str) or len(expression) > 512:
            expression = None
        feedback = public_feedback(task, expression)
        score = feedback["passed"]
        no_progress = 0 if score > previous_score else no_progress + 1
        previous_score = score
        stalled = no_progress >= 2
        style = policy.feedback
        if stalled and policy.on_stall in {"expand", "replan"}:
            style = "full"
        trace.append({"kind": "edit", "expression": expression, "public": feedback,
                      "feedback_sent": style, "no_progress": no_progress,
                      "stall_action": policy.on_stall if stalled and policy.on_stall != "off" else None})
        history.append({"expression": expression, "public": format_feedback(feedback, style)})
        if score == feedback["total"]:
            stop_reason = "public_pass"
            break
        if stalled and policy.on_stall == "stop":
            stop_reason = "stall"
            break
        failure = {
            "cases": [case for case in feedback["cases"] if case["actual"] != case["expected"]],
            "error": feedback.get("error"),
        }
        signature = digest(failure)
        repeats = repeats + 1 if signature == previous else 1
        previous = signature
        global_replan = policy.replan_after and repeats >= policy.replan_after
        state_replan = stalled and policy.on_stall == "replan"
        # A planner call is useful only if another edit can still follow it.
        edit_remaining = len(history) < policy.max_edits
        call_room = call_cap is None or len(calls) + 1 < call_cap
        if (global_replan or state_replan) and edit_remaining and call_room:
            response = call(PLANNER, descriptor | {"attempts": history[-policy.retain_attempts:]}, "replan")
            if response is None:
                break
            proposal = response.get("plan")
            plan = proposal[:1200] if isinstance(proposal, str) else None
            trace.append({"kind": "replan", "plan": plan, "trigger": "stall" if state_replan else "repeat"})
            repeats, previous, no_progress = 0, None, 0

    passed, hits, total = private_score(task, expression)
    return {
        "task": task.id, "family": task.family, "seed": seed, "policy": asdict(policy),
        "passed": passed and stop_reason == "public_pass",
        "private_hits": hits, "private_total": total, "calls": calls, "trace": trace,
        "stop_reason": stop_reason, "seconds": round(monotonic() - start, 6),
    }

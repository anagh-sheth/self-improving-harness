from dataclasses import asdict
from io import BytesIO
import json
import tempfile
import unittest
from unittest.mock import patch

from harnesslab.expression import ExpressionError, compile_expression
from harnesslab.journal import open_journal
from harnesslab.metrics import paired_pass_delta
from harnesslab.model import Endpoint, Fixture, ModelError, Reply
from harnesslab.policy import Policy, policy_space
from harnesslab.runner import private_score, rollout
from harnesslab.search import Experiment, representative_traces
from harnesslab.symbolic import Symbolic
from harnesslab.tasks import TASKS


class ExpressionTests(unittest.TestCase):
    def test_interprets_rounding_and_lazy_branches(self):
        expression = compile_expression("x // y if y != 0 else 0", ("x", "y"))
        self.assertEqual(expression({"x": -7, "y": 2}), -4)
        self.assertEqual(expression({"x": -7, "y": 0}), 0)

    def test_rejects_non_grammar_and_excessive_values(self):
        for invalid in ("x.bit_length()", "int(x)", "[x][0]", "x ** 5", "True", "x+" * 200 + "x"):
            with self.subTest(invalid=invalid), self.assertRaises(ExpressionError):
                compile_expression(invalid, ("x",))
        expression = compile_expression("1000000000000 * x", ("x",))
        with self.assertRaises(ExpressionError):
            expression({"x": 100000})

    def test_independent_market_kernel_examples(self):
        expected = {
            "crossed-book": [2, 0, -1],
            "fee-rebate": [1, -1],
            "bounded-fill": [4, 0],
            "lot-count": [2, -2, 0],
            "basis-points": [400, -1000],
            "two-sided-spread": [4000, 0, 0],
            "midpoint-clamp": [-4, 4, -1],
            "odd-tick": [13, -7, 1],
        }
        for task in TASKS:
            if task.id in expected:
                with self.subTest(task=task.id):
                    self.assertEqual([result for _, result in task.examples()], expected[task.id])

    def test_task_contracts(self):
        self.assertEqual(len(TASKS), len({task.id for task in TASKS}))
        self.assertEqual(len(TASKS), 40)
        for task in TASKS:
            with self.subTest(task=task.id):
                starter = compile_expression(task.starter, task.names)
                self.assertTrue(any(starter(inputs) != expected for inputs, expected in task.examples()))
                self.assertTrue(private_score(task, task.reference)[0])
                self.assertTrue(set(task.public).isdisjoint(task.private_cases()))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.config = {"budget": 2, "dev_trials": 1, "test_trials": 1, "seeds": [17], "workers": 2}

    def test_policy_space_disallows_python_type_coercion_and_extra_keys(self):
        self.assertEqual(len(set(policy_space())), 54)
        for edits in ({"max_edits": True}, {"max_edits": 2.0}, {"tool": "shell"}, {"max_edits": 3}):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                Policy().patch(edits)

    def test_replan_only_uses_public_feedback(self):
        class RecordingFixture(Fixture):
            def __init__(self):
                super().__init__(TASKS)
                self.payloads = []

            def call(self, instruction, payload, seed):
                self.payloads.append(json.dumps(payload))
                return super().call(instruction, payload, seed)

        model = RecordingFixture()
        task = TASKS[0]
        baseline = rollout(task, Policy(), model, 17)
        repaired = rollout(task, Policy(replan_after=1), model, 17)
        self.assertTrue(baseline["passed"] and repaired["passed"])
        self.assertEqual(len(baseline["calls"]) - len(repaired["calls"]), 1)
        self.assertNotIn(task.reference, "".join(model.payloads[:-3]))
        self.assertNotIn("private_hits", "".join(model.payloads))

    def test_holdout_is_frozen_and_resume_reuses_rollouts(self):
        fixture = Fixture(TASKS)
        with tempfile.TemporaryDirectory() as directory:
            with open_journal(directory, self.config) as journal:
                experiment = Experiment(TASKS, fixture, fixture, journal, self.config)
                with self.assertRaises(RuntimeError):
                    experiment.evaluate("too-early", "test", Policy(), 17, 1)
                initial = experiment.run()
                count = len(journal.rows("rollout"))
                self.assertIsNotNone(journal.get("freeze", "selection"))
                self.assertEqual(len(initial["decisions"]), 6)
                self.assertEqual(initial["test"]["trace"]["trials"], 20)
                trace_decisions = [row for row in initial["decisions"] if "/trace/" in row["key"]]
                trace_ids = {
                    item["id"] for _, row in journal.rows("rollout") for item in representative_traces([row])
                }
                self.assertTrue(set(trace_decisions[0]["evidence"]) <= trace_ids)
                self.assertEqual(journal.get("freeze", "selection"), initial["frozen_selection"])
            with open_journal(directory, self.config) as journal:
                with patch.object(fixture, "call", side_effect=AssertionError("resume sent a request")):
                    rerun = Experiment(TASKS, fixture, fixture, journal, self.config).run()
                self.assertEqual(initial, rerun)
                self.assertEqual(count, len(journal.rows("rollout")))
            with self.assertRaises(ValueError), open_journal(directory, self.config | {"budget": 3}):
                pass

    def test_lock_allows_a_single_coordinator(self):
        with tempfile.TemporaryDirectory() as directory:
            with open_journal(directory, self.config):
                with self.assertRaises(ValueError), open_journal(directory, self.config):
                    pass

    def test_completed_rollouts_survive_provider_failure(self):
        class FailOnce(Fixture):
            def __init__(self):
                super().__init__(TASKS)
                self.failed = False

            def call(self, instruction, payload, seed):
                if payload.get("task") == TASKS[0].id and not self.failed:
                    self.failed = True
                    raise ModelError("test outage")
                return super().call(instruction, payload, seed)

        model = FailOnce()
        with tempfile.TemporaryDirectory() as directory, open_journal(directory, self.config) as journal:
            experiment = Experiment(TASKS, model, model, journal, self.config)
            with self.assertRaises(ModelError):
                experiment.evaluate("resume", "dev", Policy(), 17, 1)
            self.assertEqual(len(journal.rows("rollout")), 11)
            self.assertEqual(len(experiment.evaluate("resume", "dev", Policy(), 17, 1)), 12)

    def test_symbolic_fixes_a_task_using_public_examples(self):
        task = TASKS[0]
        reply = Symbolic().call("solve", {
            "task": "new-id-not-in-corpus", "starter": task.starter,
            "attempts": [{"expression": task.starter, "public": {
                "cases": [{"inputs": inputs, "expected": expected} for inputs, expected in task.examples()],
            }}],
            "inputs": dict(zip(task.names, task.domains)),
        }, 122)
        self.assertTrue(private_score(task, reply.data["expression"])[0])

    def test_invalid_evidence_calls_are_logged_with_matched_fallback(self):
        class InvalidProposer:
            def call(self, instruction, payload, seed):
                self.payload = payload
                return Reply({"edits": {"replan_after": 1}, "hypothesis": "Test", "evidence": ["bogus"]},
                             20, "test")

        fake = InvalidProposer()
        with tempfile.TemporaryDirectory() as directory, open_journal(directory, self.config) as journal:
            experiment = Experiment(TASKS, Fixture(TASKS), fake, journal, self.config)
            rows = experiment.evaluate("baseline", "dev", Policy(), 17, 1)
            result = experiment.proposal("trace", 17, 1, Policy(), rows, [Policy()])
            self.assertEqual(result["source"], "random_fallback")
            self.assertEqual(result["tokens"], 20)
            self.assertTrue(fake.payload["traces"])
            self.assertNotEqual(result["candidate"], asdict(Policy()))


class EndpointAndStatisticsTests(unittest.TestCase):
    def test_http_contract_and_usage(self):
        body = {"model": "fixed-version", "system_fingerprint": "a1", "usage": {"total_tokens": 42},
                "choices": [{"message": {"content": '{"expression":"x"}'}}]}
        endpoint = Endpoint("http://127.0.0.1:8000/v1", "fixed-version", seed_requests=True)
        with patch("urllib.request.urlopen", return_value=BytesIO(json.dumps(body).encode())) as request:
            response = endpoint.call("test instructions", {"x": 1}, 7)
        request_data = request.call_args.args[0]
        self.assertEqual(request_data.full_url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(json.loads(request_data.data)["seed"], 7)
        self.assertEqual(response, Reply({"expression": "x"}, 42, "fixed-version", "a1"))

    def test_endpoint_through_full_search(self):
        fixture = Fixture(TASKS)

        def send(request, timeout):
            body = json.loads(request.data)
            instructions, payload = [message["content"] for message in body["messages"]]
            result = fixture.call(instructions, json.loads(payload), body["seed"])
            response = {
                "choices": [{"message": {"content": json.dumps(result.data)}}],
                "model": "fixture-http", "usage": {"total_tokens": 123},
            }
            return BytesIO(json.dumps(response).encode())

        model = Endpoint("http://127.0.0.1:8000/v1", "fixture-http", seed_requests=True)
        config = {"budget": 1, "dev_trials": 1, "test_trials": 1, "seeds": [17], "workers": 2}
        with tempfile.TemporaryDirectory() as directory, open_journal(directory, config) as journal:
            with patch("urllib.request.urlopen", side_effect=send):
                report = Experiment(TASKS, model, model, journal, config).run()
        score = report["test"]["trace"]
        self.assertEqual(score["tokens"], 123 * score["model_calls"])
        self.assertEqual(report["optimization_cost"]["trace"]["proposer_tokens"], 123)

    def test_provider_error_is_distinct_from_a_failed_task(self):
        with patch("urllib.request.urlopen", side_effect=TimeoutError()):
            with self.assertRaises(ModelError):
                Endpoint("http://127.0.0.1:8000/v1", "model").call("prompt", {}, 1)

    def test_paired_bootstrap_clusters_by_task(self):
        base = [{"task": task, "seed": seed, "passed": False} for task in ("a", "b") for seed in (1, 2)]
        trace = [row | {"passed": row["task"] == "a"} for row in base]
        delta = paired_pass_delta(trace, base)
        self.assertEqual(delta["delta"], .5)
        self.assertEqual(delta["task_clusters"], 2)
        with self.assertRaises(ValueError):
            paired_pass_delta(trace[:-1], base)


if __name__ == "__main__":
    unittest.main()

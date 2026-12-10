from dataclasses import asdict
from io import BytesIO
import json
import tempfile
import unittest
from unittest.mock import patch

from harnesslab.metrics import budget_curve, paired_pass_delta
from harnesslab.journal import open_journal
from harnesslab.model import CATALOG_PROPOSER, Endpoint, ModelError, Reply
from harnesslab.policy import Policy
from harnesslab.runner import private_score, rollout
from harnesslab.search import Experiment, trace_id
from harnesslab.stream import STREAM_TASKS
from harnesslab.symbolic import Symbolic


class ScriptedModel:
    def __init__(self, expressions, tokens=40):
        self.expressions = iter(expressions)
        self.tokens = tokens
        self.payloads = []

    def call(self, instruction, payload, seed):
        self.payloads.append(payload)
        return Reply({"expression": next(self.expressions)}, self.tokens, "test")


class StreamingStudyTests(unittest.TestCase):
    def test_holdout_families_are_absent_from_development_and_validation(self):
        test = {task.family for task in STREAM_TASKS if task.split == "test"}
        search = {task.family for task in STREAM_TASKS if task.split != "test"}
        self.assertEqual(len(test), 5)
        self.assertTrue(test.isdisjoint(search))
        for task in STREAM_TASKS:
            with self.subTest(task=task.id):
                starter = task.compile(task.starter)
                self.assertFalse(private_score(task, task.starter)[0])
                reveals_defect = any(starter(inputs) != expected for inputs, expected in task.examples())
                self.assertEqual(reveals_defect, task.id != "late-margin")
                self.assertTrue(all(inputs not in task.public for inputs, _ in task.private_examples()))

    def test_oracle_checks_every_event_not_just_final_state(self):
        task = next(task for task in STREAM_TASKS if task.id == "idempotent-fill")
        replay = {"initial": 0, "events": [(5, 10, 0, 1), (5, 10, 0, 0), (0, 10, 2, 0)]}
        self.assertEqual(task.expected(replay), [5, 5, 0])
        self.assertEqual(task.compile(task.starter)(replay), [5, 10, 0])
        self.assertTrue(private_score(task, "0 if kind == 2 else (state+value if fresh else state)")[0])

    def test_private_gate_catches_public_pass_that_breaks_a_later_case(self):
        task = next(task for task in STREAM_TASKS if task.id == "late-margin")
        case = {"initial": 0, "events": [(1, 5, 1, 1)]}
        self.assertEqual(task.expected(case), [0])
        self.assertEqual(task.compile(task.starter)(case), [-4])
        result = rollout(task, Policy(), ScriptedModel([task.starter]), 5)
        self.assertEqual(result["stop_reason"], "public_pass")
        self.assertFalse(result["passed"])

    def test_stall_exposes_full_feedback_even_when_failure_signature_changes(self):
        task = STREAM_TASKS[0]
        model = ScriptedModel(["100", "200", "min(limit,max(-limit,state+value))"])
        policy = Policy(feedback="status", replan_after=0, on_stall="expand")
        result = rollout(task, policy, model, 5)
        self.assertTrue(result["passed"])
        self.assertNotIn("cases", model.payloads[1]["attempts"][-1]["public"])
        self.assertIn("cases", model.payloads[2]["attempts"][-1]["public"])
        self.assertEqual(result["trace"][1]["stall_action"], "expand")

    def test_call_cap_leaves_room_for_an_edit_instead_of_spending_last_call_on_planner(self):
        task = STREAM_TASKS[0]
        model = ScriptedModel(["100", "min(limit,max(-limit,state+value))"])
        result = rollout(task, Policy(replan_after=1), model, 5, call_cap=2)
        self.assertTrue(result["passed"])
        self.assertEqual([call["kind"] for call in result["calls"]], ["edit", "edit"])

    def test_token_ceiling_rejects_over_budget_replies_and_tracks_usage(self):
        task = STREAM_TASKS[0]
        expression = "min(limit,max(-limit,state+value))"
        result = rollout(task, Policy(), ScriptedModel([expression]), 5, token_ceiling=39)
        self.assertEqual(result["stop_reason"], "token_ceiling")
        self.assertFalse(result["passed"])
        self.assertEqual(result["calls"][0]["tokens"], 40)
        exact = rollout(task, Policy(), ScriptedModel([expression]), 5, token_ceiling=40)
        self.assertTrue(exact["passed"])
        with self.assertRaises(ModelError):
            rollout(task, Policy(), ScriptedModel([expression], tokens=None), 5, token_ceiling=40)

    def test_curves_use_common_thresholds_and_family_clusters(self):
        rows = [
            {"task": task, "family": family, "seed": 1, "passed": passed, "calls": [{"tokens": cost}]}
            for task, family, passed, cost in (("a", "x", True, 50), ("b", "x", True, 100), ("c", "y", False, 100))
        ]
        control = [row | {"passed": False} for row in rows]
        curve = budget_curve({"trace": rows, "control": control}, token_ceiling=100)
        self.assertEqual(curve["thresholds"][-1], 100)
        self.assertEqual(curve["solve_rates"]["trace"][-1], 2 / 3)
        delta = paired_pass_delta(rows, control, cluster_key="family")
        self.assertEqual(delta["family_clusters"], 2)
        self.assertEqual(delta["delta"], .5)


class CatalogTests(unittest.TestCase):
    def test_endpoint_schema_limits_policy_and_evidence_ids(self):
        model = Endpoint("http://127.0.0.1:8000/v1", "test")
        response = {"choices": [{"message": {"content": '{"choice":"C1","evidence":"E1","reason":"test"}'}}]}
        with patch("urllib.request.urlopen", return_value=BytesIO(json.dumps(response).encode())) as request:
            result = model.call(CATALOG_PROPOSER, {"catalog": [{"id": "C1"}], "traces": [{"id": "E1"}]}, 3)
        fields = json.loads(request.call_args.args[0].data)["response_format"]["json_schema"]["schema"]["properties"]
        self.assertEqual(fields["choice"]["enum"], ["C1"])
        self.assertEqual(fields["evidence"]["enum"], ["E1"])
        self.assertEqual(result.data["choice"], "C1")

    def test_catalog_selection_resolves_public_alias_to_saved_evidence(self):
        class Proposer:
            def call(self, instruction, payload, seed):
                self.payload = payload
                return Reply({"choice": payload["catalog"][0]["id"], "evidence": "E1", "reason": "test"}, 17, "test")

        solver, proposer = Symbolic(), Proposer()
        config = {"budget": 1, "dev_trials": 1, "test_trials": 1, "seeds": [3], "workers": 1,
                  "adaptive": True, "proposal_catalog": True}
        baseline = Policy()
        row = rollout(STREAM_TASKS[0], baseline, solver, 9)
        with tempfile.TemporaryDirectory() as directory, open_journal(directory, config) as journal:
            experiment = Experiment(STREAM_TASKS, solver, proposer, journal, config)
            result = experiment.proposal("trace", 3, 1, baseline, [row], [baseline])
        self.assertEqual(result["source"], "proposer")
        self.assertEqual(result["evidence"], [trace_id(row)])
        self.assertEqual(result["candidate"], asdict(baseline) | proposer.payload["catalog"][0]["edits"])


if __name__ == "__main__":
    unittest.main()

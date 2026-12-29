"""Small synthetic folds with independently checkable outcomes."""

import json
import unittest
from collections import Counter

from src.evaluate import Record, cross_validate, decisions, describe, interpret, metrics, rank
from src.parse import GrepInvocation

X = ("-a", "-i", "-n")
Y = ("-b", "-i", "-n")
Z = ("-b", "-i", "-n", "-r")
FIVE = Z + ("-v",)
LINUX = "GameServerManagers/LinuxGSM"


def record(repo, options, task=None, *, visible=None, warning=False):
    call = GrepInvocation("synthetic", 1, 1, options, options if visible is None else visible,
                          "dynamic" if options is None else None, warning)
    return Record("agent" if task else "script", repo, call, task_id=task)


class EvaluationTests(unittest.TestCase):
    def test_limits_and_exact_match(self):
        for size in range(6):
            flags = decisions(FIVE[:size], {Y}, {Z})
            self.assertEqual(flags["two"], size <= 2)
            self.assertEqual(flags["four"], size <= 4)
            self.assertEqual(flags["script"], size <= 2 or size == 3)
            self.assertEqual(flags["agent"], size <= 2 or size == 4)

    def test_eligible_and_ties(self):
        counts = Counter({FIVE: 100, (): 100, Z: 4, Y: 3, X: 3})
        self.assertEqual(list(rank(counts, 2)), [Z, X])
        self.assertEqual(list(rank(counts, 3)), [Z, X, Y])
        self.assertEqual(rank(Counter([X, X]), 3), {X: 2})

    def setUp(self):
        self.tasks = {"a1": "a", "a2": "a", "b1": "b", "b2": "b", "empty": "c"}
        self.records = [
            record("a", (), "a1"), record("a", X, "a1"), record("a", X, "a1"),
            record("a", Y, "a2"), record("b", Y, "b1"), record("b", FIVE, "b1"),
            record("b", None, "b2", visible=Z), record("s", X),
        ]

    def run_mode(self, mode="strict"):
        view = interpret(self.records, mode)
        return cross_validate(mode, self.records, view, self.tasks)

    def test_training_excludes_held_out_repository(self):
        folds, predictions = self.run_mode()
        self.assertEqual(json.loads(folds[0]["agent_selection"]), [[list(Y), 1]])
        self.assertEqual(json.loads(folds[1]["agent_selection"]), [[list(X), 2], [list(Y), 1]])
        self.assertFalse(predictions[1]["agent"])
        self.assertTrue(predictions[1]["script"])
        self.assertEqual(folds[2]["test_calls"], 0)

    def test_once_per_retained_occurrence(self):
        _, predictions = self.run_mode()
        self.assertCountEqual([p["record_id"] for p in predictions], range(6))
        self.assertEqual([p["task_id"] for p in predictions].count("a1"), 3)

    def test_tasks_recovery_and_contributions(self):
        _, predictions = self.run_mode()
        rows, contributions = metrics("strict", predictions, self.tasks)
        self.assertEqual([r["covered"] for r in rows], [1, 5, 3, 3])
        self.assertEqual([r["complete"] for r in rows], [0, 2, 1, 1])
        self.assertEqual(rows[0]["tasks_excluded"], 2)
        self.assertEqual(rows[0]["tasks"], 3)
        self.assertEqual(rows[3]["recovery_pct"], "50.0000")
        gains = [c for c in contributions if c["strategy"] == "agent" and c["outcome"] == "added"]
        self.assertEqual([(c["calls"], c["repos"]) for c in gains], [(2, 2)])

    def test_zero_denominator(self):
        self.records = [record("a", (), "a1"), record("b", FIVE, "b1")]
        _, predictions = self.run_mode()
        for calls in (predictions, []):
            rows, _ = metrics("strict", calls, self.tasks)
            self.assertTrue(all(r["recovery_pct"] == "NA" for r in rows))

    def test_distinct_recomputes_selection_and_coverage(self):
        repeated = ("-e", "-e", "-n")
        self.records = [record("a", repeated, "a1"), record("s", repeated)]
        folds, predictions = self.run_mode("distinct")
        self.assertEqual(folds[0]["script_count"], 0)
        self.assertTrue(predictions[0]["two"])
        folds, predictions = self.run_mode()
        self.assertEqual(folds[0]["script_count"], 1)
        self.assertFalse(predictions[0]["two"])

    def test_independent_modes(self):
        self.records.extend([record(LINUX, Z, warning=True), record(LINUX, Z),
                             record("s", Y), record("s", None, visible=FIVE)])
        for mode, expected in (("visible", [Z, X, Y]), ("no_linuxgsm", [X, Y]),
                               ("no_warnings", [X, Y, Z]), ("budget_two", [Z, X]),
                               ("strict", [Z, X, Y])):
            folds, predictions = self.run_mode(mode)
            selected = json.loads(folds[0]["script_selection"])
            self.assertEqual([tuple(pair[0]) for pair in selected], expected)
            self.assertEqual(len(predictions), 7 if mode == "visible" else 6)
            self.assertEqual(folds[0]["agent_count"], 2 if mode == "visible" else 1)

    def test_equal_budget_is_fold_specific(self):
        self.records.append(record("s", Z))
        folds, _ = self.run_mode("equal_budget")
        self.assertEqual([f["agent_count"] for f in folds], [1, 2, 2])
        self.assertTrue(all(f["agent_count"] == f["script_count"] for f in folds))

    def test_distribution_and_exclusions(self):
        rows, combos = describe("strict", self.records, interpret(self.records, "strict"), self.tasks)
        pooled = next(r for r in rows if r["repo"] == "ALL" and r["workload"] == "agent")
        self.assertEqual((pooled["n0"], pooled["n3"], pooled["n5plus"]), (1, 4, 1))
        self.assertEqual((pooled["excluded"], pooled["distinct"]), (1, 4))
        self.assertEqual(sum(c["frequency"] for c in combos if c["repo"] == "a"), 4)


if __name__ == "__main__":
    unittest.main()

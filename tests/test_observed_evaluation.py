"""Check error counting, observed rounds and use of historical client states."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.audit_detection_series import audit, error_summary
from tefed import engine
from tefed.data import load_manifest
from tefed.software_fixture import create_fixture


class ObservedEvaluationTests(unittest.TestCase):
    def test_misses_class_errors_and_duplicate_detections_are_separate(self):
        box = {"class_id": 0, "box": [0, 0, .5, .5]}
        targets = {"a": [box], "b": [box], "c": [box]}
        predictions = {"a": [dict(box, score=.9), dict(box, score=.8)],
                       "b": [dict(box, class_id=1, score=.75)], "c": []}
        result = error_summary(targets, predictions, max_detections=100, score_floor=.5)
        self.assertEqual(result["unmatched_targets"], 1)
        self.assertEqual(result["unmatched_predictions"], 1)
        self.assertEqual(result["matched_fraction"], 2/3)
        self.assertEqual(result["class_distribution_given_match"], {"0": {"0": .5, "1": .5}})
        self.assertEqual(result["correct_class_given_match"], .5)
        self.assertEqual(result["signed_xyxy_sample_sd"], [0.] * 4)
        empty = error_summary(targets, predictions, max_detections=100, score_floor=1)
        self.assertIsNone(empty["correct_class_given_match"])
        self.assertIsNone(empty["signed_xyxy_sample_sd"])

    def test_lag_uses_exact_round_or_earliest_available_state(self):
        history = [{"round_index": t, "reuse_input_states": {"a": t}} for t in range(8)]
        for lag in (0, 1, 3, 5, 10):
            expected = max(0, 8 - lag)
            self.assertEqual(engine.reuse_states_at_lag({"a": 8}, history, lag), (expected, {"a": expected}))
        with self.assertRaisesRegex(ValueError, "historical"):
            engine.reuse_states_at_lag({"b": 8}, history, 3)
        for value in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "reuse_state_lag"):
                engine.validate_run_config({"decision": {"reuse_state_lag": value}})

    def test_frozen_exports_and_live_state_lag(self):
        torch.set_num_threads(2)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = create_fixture(root / "data")
            cfg["decision"]["reuse_state_lag"] = 3
            cfg["evaluation"].update(monitor_every=2, hard_preset="nir_noise=0.04", views=["hard"])
            run = root / "run"
            result = engine.run_experiment(cfg, seed=17, output_dir=run)
            self.assertEqual([r["effective_reuse_lag"] for r in result["rounds"]], [0, 1])
            decisions = (run / "reuse_decisions.jsonl").read_text().splitlines()
            for line in decisions:
                row = json.loads(line)
                self.assertEqual(row["state_round_index"], 0)
                self.assertEqual(row["state"], result["rounds"][0]["reuse_input_states"][row["client_id"]])
            manifest = load_manifest(cfg["experiment"]["manifest"])
            report = audit(manifest, run, "hard", .1)
            self.assertEqual([v["round"] for v in report["monitoring"]], [2])
            self.assertEqual(report["data_origin"], "software_fixture")
            self.assertEqual(report["final"]["hard_preset"], "nir_noise=0.04")
            self.assertEqual(report["final"]["metrics"], report["monitoring"][0]["metrics"])
            path = run / "predictions" / "hard.jsonl"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Prediction file differs"):
                audit(manifest, run, "hard", .1)

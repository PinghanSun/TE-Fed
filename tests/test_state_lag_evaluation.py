"""State delay during selection and AP replay from the final detector."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from scripts.audit_detection_series import audit
from scripts.evaluate_state_lag import check_lag, evaluate, response_terms
from tefed import engine
from tefed.data import load_manifest
from tefed.software_fixture import create_fixture


class StateLagTests(unittest.TestCase):
    def test_response_terms_share_quality_and_risk(self):
        for lag in (0, 1, 3, 5, 10):
            left, right = response_terms(lag, False), response_terms(lag, True)
            self.assertEqual(left.pop("matching_contribution"), 0)
            self.assertAlmostEqual(right.pop("matching_contribution"), 1.75 / (5 + lag))
            self.assertEqual(left, right)
        self.assertAlmostEqual(response_terms(5, True)["shared_quality"], 0.85)
        self.assertAlmostEqual(response_terms(10, False)["shared_risk"], 0.01)
        for lag in (True, -1, 0.5):
            with self.assertRaises(ValueError):
                response_terms(lag, True)

    def test_matched_selection_and_independent_control(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            status = {"status": "completed", "completed_rounds": 3}
            (root / "status.json").write_text(json.dumps(status))
            cfg = {"experiment": {"method": "tefed", "rounds": 3}, "decision": {}}
            checkpoint = {"config": cfg, "states": {"a": {}}, "round_index": 2, "completed_rounds": 3}
            rows = [{"round_index": t, "clients": {"a": {}}, "reuse_selected_ids": {"a": []}}
                    for t in range(3)]
            decisions = [{"round_index": t, "client_id": "a", "audit": []} for t in range(3)]

            def write():
                for key, records in (("rounds", rows), ("reuse_decisions", decisions)):
                    (root / f"{key}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

            write()
            self.assertEqual(check_lag(root, checkpoint)["rounds_at_requested_lag"], 3)
            cfg["decision"] = {"selection_mode": "independent"}
            self.assertEqual(check_lag(root, checkpoint)["selection_mode"], "independent")
            cfg["decision"]["reuse_state_lag"] = 1
            with self.assertRaisesRegex(ValueError, "positive lag"):
                check_lag(root, checkpoint)
            cfg["decision"]["selection_mode"] = "matched"
            with self.assertRaisesRegex(ValueError, "Inconsistent lag"):
                check_lag(root, checkpoint)
            for t in range(3):
                source = max(0, t - 1)
                rows[t].update(requested_reuse_lag=1, effective_reuse_lag=t-source,
                               reuse_state_round=source, reuse_input_states={"a": {"q": t/3}})
                decisions[t].update(state_round_index=source, effective_reuse_lag=t-source,
                                    state={"q": source/3})
            rows[2]["reuse_selected_ids"]["a"] = ["case"]
            decisions[2]["audit"] = [{"reason": "selected", "case_id": "case"}]
            write()
            report = check_lag(root, checkpoint)
            self.assertEqual(report["rounds_at_requested_lag"], 2)
            self.assertEqual(report["case_selections_with_delayed_state"], 1)
            decisions[2]["audit"] = []
            write()
            with self.assertRaisesRegex(ValueError, "Selected cases differ"):
                check_lag(root, checkpoint)
            decisions[2]["audit"] = [{"reason": "selected", "case_id": "case"}]
            decisions[0].pop("state_round_index")
            write()
            with self.assertRaisesRegex(ValueError, "state_round_index"):
                check_lag(root, checkpoint)
            decisions[0]["state_round_index"] = 0
            decisions[2]["state"] = {"q": 1}
            write()
            with self.assertRaisesRegex(ValueError, "Selection state differs"):
                check_lag(root, checkpoint)
            decisions.pop()
            write()
            with self.assertRaisesRegex(ValueError, "Missing client-round"):
                check_lag(root, checkpoint)

    def test_frozen_detector_and_independent_rescoring(self):
        torch.set_num_threads(2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = create_fixture(root / "data")
            cfg["decision"]["reuse_state_lag"] = 1
            cfg["evaluation"]["views"] = ["hard"]
            run = root / "training"
            trained = engine.run_experiment(cfg, seed=17, output_dir=run)
            out = root / "recheck"
            with patch("scripts.evaluate_state_lag.response_terms", return_value={"test_only": True}):
                result = evaluate(run, out)
            self.assertTrue(result["test_mode"])
            self.assertEqual(result["data_origin"], "software_fixture")
            self.assertEqual(result["training"]["requested_lag"], 1)
            self.assertTrue(result["detector_evaluation"]["replay_verified"])
            self.assertEqual(result["analytical_terms"], {"test_only": True})
            manifest = load_manifest(cfg["experiment"]["manifest"])
            rescored = audit(manifest, out, "hard", .001)["final"]
            self.assertEqual(result["detector_evaluation"]["metrics"], rescored["metrics"])
            self.assertEqual(trained["metrics"]["hard"]["mAP50"], rescored["metrics"]["mAP50"])
            with self.assertRaises(FileExistsError):
                evaluate(run, out)
            sidecar = run / "predictions" / "evaluation_manifest.json"
            original = sidecar.read_bytes()
            changed = json.loads(original)
            changed["model_identity"]["router_sha256"] = "0" * 64
            sidecar.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "router_sha256"):
                evaluate(run, root / "invalid")
            sidecar.write_bytes(original)
            (run / "calibration.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "calibration_sha256"):
                evaluate(run, root / "invalid")
            self.assertFalse((root / "invalid").exists())

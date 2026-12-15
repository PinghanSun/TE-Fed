"""Check identities and reference values before replaying archived predictions."""
import hashlib
import json
import unittest

from scripts.evaluate_archived_primary import (checked_rows, compare_protocol_records, panel_bindings,
                                             primary_members, reference_scores, tomato_resource_table, SEEDS, VIEWS)


class ArchiveIdentityTests(unittest.TestCase):
    member = {"run_id": "r", "dataset": "Tomato", "method": "TE-Fed", "analysis": "primary",
              "block_seed": "2026102801", "context_id": "paired-1"}

    def test_run_and_paired_cell_must_be_unique(self):
        for second in (self.member, dict(self.member, run_id="r2")):
            with self.assertRaisesRegex(ValueError, "Duplicate primary membership"):
                primary_members([self.member, second])

    def test_prediction_and_score_rows_cannot_change_run_metadata(self):
        base = dict(self.member, view="Hard", checkpoint="300")
        for field, change in {"dataset": "DroneVehicle", "method": "FedAvg",
                              "block_seed": "2026102802", "context_id": "paired-2"}.items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                list(checked_rows([dict(base, **{field: change})], {"r": self.member}))

    def test_rejects_duplicate_and_invalid_reference_scores(self):
        row = dict(self.member, checkpoint="300", view="Hard", metric="mAP50", score_fraction=".5")
        members = {"r": self.member}
        with self.assertRaisesRegex(ValueError, "Duplicate reference score"):
            reference_scores([row, row], members)
        for value in ("NaN", "inf", "-.01", "1.01"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid reference score"):
                reference_scores([dict(row, score_fraction=value)], members)

    def test_participating_and_unseen_must_use_the_same_ground_truth(self):
        rows = [dict(context_id="paired-1", view=view, population_id="panel", GT_sha256="sha")
                for view in VIEWS]
        panel_bindings(rows, {"r": self.member})
        for field in ("population_id", "GT_sha256"):
            changed = [dict(row, **{field: "other"}) if row["view"] == "Unseen" else row for row in rows]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Paired ground truth"):
                panel_bindings(changed, {"r": self.member})

    def test_protocol_comparison_preserves_disagreeing_declarations_and_checks_hashes(self):
        from io import BytesIO
        from zipfile import ZipFile

        spec_path = "experiment/model_spec.json"
        code_path = "archive_inputs/score_rules.py"
        rules_path = "TEFED八项操作定义/07_已有分数计算规则.json"
        spec = {"native_detector_training": False, "physical_hardware_measurement": False}
        spec_bytes = json.dumps(spec).encode()
        rules = {k: True for k in spec}
        rules.update(source_file=f"test ZIP / {spec_path} and {code_path}",
                     source_spec_actual_sha256=hashlib.sha256(spec_bytes).hexdigest(),
                     source_code_actual_sha256=hashlib.sha256(b"generator").hexdigest())
        with ZipFile(BytesIO(), "w") as archive:
            archive.writestr(spec_path, spec_bytes)
            archive.writestr(code_path, b"generator")
            archive.writestr("other.py", b"unrelated")
            archive.writestr("process/04_latency/protocol.json", json.dumps(
                dict(execution_type="test", clock_domain="virtual", native_timing_executed=False)))
            with ZipFile(BytesIO(), "w") as supplement:
                supplement.writestr(rules_path, json.dumps(rules))
                report = compare_protocol_records(archive, supplement)
                self.assertEqual(report["source_hashes_verified"][code_path], rules["source_code_actual_sha256"])
                self.assertEqual(set(report["differing_fields"]), set(spec))
                self.assertIs(report["archive"]["native_detector_training"], False)
                self.assertIs(report["supplement"]["native_detector_training"], True)
            for key in ("source_spec_actual_sha256", "source_code_actual_sha256"):
                with self.subTest(field=key), ZipFile(BytesIO(), "w") as supplement:
                    supplement.writestr(rules_path, json.dumps(dict(rules, **{key: "wrong"})))
                    with self.assertRaisesRegex(ValueError, "references different bytes"):
                        compare_protocol_records(archive, supplement)
            with ZipFile(BytesIO(), "w") as supplement:
                missing = dict(rules, source_file=f"test ZIP / {spec_path} and missing.py")
                supplement.writestr(rules_path, json.dumps(missing))
                with self.assertRaisesRegex(ValueError, "source_file"):
                    compare_protocol_records(archive, supplement)
            with ZipFile(BytesIO(), "w") as supplement:
                del rules["source_file"]
                supplement.writestr(rules_path, json.dumps(rules))
                self.assertEqual(compare_protocol_records(archive, supplement), report)
                archive.writestr("copy.py", b"generator")
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    compare_protocol_records(archive, supplement)

    def test_resource_table_amortizes_totals_and_preserves_p95_and_peak_units(self):
        rows = []
        for method in ("FedAvg", "FedProx", "Server-MoE", "Generic HC", "TE-Fed"):
            for i, seed in enumerate(SEEDS):
                rows.append(dict(self.member, method=method, run_id=f"{method}-{seed}", block_seed=str(seed),
                                 checkpoint="300", actual_clients="4", resource_scope="fixture",
                                 cumulative_payload_MB=str(600 + 300*i), cumulative_time_seconds="1500",
                                 cumulative_energy_kJ="900", request_P95_ms=str(100 + i), server_peak_GiB="4.5"))
        members = {r["run_id"]: r for r in rows}
        result = tomato_resource_table(rows, members)
        self.assertEqual(result["means"]["TE-Fed"], dict(transfer_MB_per_round=4, seconds_per_round=5,
                          kJ_per_round=3, request_P95_ms=102, server_peak_GiB=4.5))
        with self.assertRaisesRegex(ValueError, "Incomplete paired"):
            tomato_resource_table(rows[1:], members)
        with self.assertRaisesRegex(ValueError, "Duplicate block"):
            tomato_resource_table(rows + rows[:1], members)
        with self.assertRaisesRegex(ValueError, "Invalid resource value"):
            tomato_resource_table([dict(rows[0], request_P95_ms="nan"), *rows[1:]], members)

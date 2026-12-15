"""Recompute round-300 primary AP directly from the archived prediction and GT arrays."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from itertools import product
import math
from pathlib import Path
import statistics
import zipfile

import numpy as np

from tefed.metrics import evaluate_detection


VIEWS = ("Participating", "Unseen", "New-client", "Hard")
METRICS = {"mAP50": "mAP50", "AP75": "AP75", "mAP50-95": "mAP50_95"}
SEEDS = range(2026102801, 2026102806)
DATASETS = ("Tomato", "DroneVehicle")
METHODS = ("Local-only", "FedAvg", "FedProx", "FedBN", "Confidence self-training",
           "Consistent-Teacher + FedAWA", "FedSTO", "FSSLOD", "ModuleFL", "Server-MoE",
           "Generic HC", "TE-Fed")


def csv_rows(archive, name, directory="results"):
    with archive.open(f"experiment/{directory}/{name}.csv") as stream:
        yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""))


def load_boxes(archive, filename, digest, *, predictions):
    payload = archive.read("experiment/" + filename)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    rows = defaultdict(list)
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        columns = [arrays[key] for key in ("image_index", "class_id", "boxes")]
        if predictions:
            columns.append(arrays["confidence"])
        for index, values in enumerate(zip(*columns, strict=True)):
            image, cls, box = values[:3]
            row = {"class_id": int(cls), "box": box.tolist()}
            if predictions:
                row.update(score=float(values[3]), source_order=index)
            rows[str(int(image))].append(row)
    return rows


def primary_members(rows):
    members = {}
    cells = set()
    for row in rows:
        if row["analysis"] != "primary":
            continue
        run = row["run_id"]
        cell = (row["dataset"], row["method"], int(row["block_seed"]))
        if run in members or cell in cells:
            raise ValueError(f"Duplicate primary membership for {run} or {cell}")
        members[run] = row
        cells.add(cell)
    if cells != set(product(DATASETS, METHODS, SEEDS)):
        raise ValueError("Primary membership differs from the paired benchmark design")
    return members


def checked_rows(rows, members, *, require_view=True):
    for row in rows:
        run = row["run_id"]
        if run not in members or row["checkpoint"] != "300":
            continue
        for field in ("dataset", "method", "block_seed", "context_id"):
            if row[field] != members[run][field]:
                raise ValueError(f"{run} {field} differs from primary membership")
        if require_view and row["view"] not in VIEWS:
            raise ValueError(f"Unknown primary view for {run}")
        yield row


def reference_scores(rows, members):
    expected = {}
    for row in checked_rows(rows, members):
        key = (row["run_id"], row["view"], row["metric"])
        score = float(row["score_fraction"])
        if key in expected:
            raise ValueError(f"Duplicate reference score for {key}")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid reference score for {key}")
        expected[key] = score
    if expected.keys() != set(product(members, VIEWS, METRICS)):
        raise ValueError("Incomplete round-300 reference scores")
    return expected


def panel_bindings(rows, members):
    contexts = {row["context_id"] for row in members.values()}
    bindings = {}
    for row in rows:
        if row["context_id"] not in contexts:
            continue
        key = (row["context_id"], row["view"])
        if key in bindings:
            raise ValueError(f"Duplicate evaluation panel for {key}")
        bindings[key] = row
    if bindings.keys() != set(product(contexts, VIEWS)):
        raise ValueError("Incomplete primary evaluation panel bindings")
    shared = {}
    for member in members.values():
        for view in VIEWS:
            row = bindings[member["context_id"], view]
            identity = (row["population_id"], row["GT_sha256"])
            panel = (member["dataset"], member["block_seed"], "Participating" if view == "Unseen" else view)
            if shared.setdefault(panel, identity) != identity:
                raise ValueError(f"Paired ground truth differs for {panel}")
    return bindings


def tomato_resource_table(rows, members):
    methods = ("FedAvg", "FedProx", "Server-MoE", "Generic HC", "TE-Fed")
    selected = {run: row for run, row in members.items()
                if row["dataset"] == "Tomato" and row["method"] in methods}
    # Only the three cumulative counters are amortized over completed rounds.
    fields = {"transfer_MB_per_round": ("cumulative_payload_MB", 300),
              "request_P95_ms": ("request_P95_ms", 1), "server_peak_GiB": ("server_peak_GiB", 1),
              "seconds_per_round": ("cumulative_time_seconds", 300),
              "kJ_per_round": ("cumulative_energy_kJ", 300)}
    blocks = {method: {} for method in methods}
    scopes = set()
    for row in checked_rows(rows, selected, require_view=False):
        method, seed = row["method"], int(row["block_seed"])
        if seed in blocks[method] or int(row["actual_clients"]) != 4:
            raise ValueError(f"Duplicate block or unexpected client count for {method} {seed}")
        block = {name: float(row[field]) / divisor for name, (field, divisor) in fields.items()}
        if not all(math.isfinite(value) and value >= 0 for value in block.values()):
            raise ValueError(f"Invalid resource value for {method} {seed}")
        blocks[method][seed] = block
        scopes.add(row["resource_scope"])
    if any(set(by_seed) != set(SEEDS) for by_seed in blocks.values()):
        raise ValueError("Incomplete paired blocks for the Tomato resource table")
    means = {method: {name: statistics.mean(row[name] for row in by_seed.values()) for name in fields}
             for method, by_seed in blocks.items()}
    return {"source": "experiment/results/resource_raw.csv", "source_scope_labels": sorted(scopes),
            "checkpoint": 300, "clients": 4, "by_seed": blocks, "means": means}


def source_code_member(archive, rules, spec_path):
    """Resolve the archived source without importing or executing it."""
    scripts = [name for name in archive.namelist() if name.endswith(".py")]
    if "source_file" in rules:
        # The operations supplement lists "<archive> / <spec> and <code>".
        source = rules["source_file"]
        if not isinstance(source, str):
            raise ValueError("Invalid source_file declaration")
        _, separator, path = source.partition(f"{spec_path} and ")
        if not separator or scripts.count(path.strip()) != 1:
            raise ValueError("source_file must identify a unique archived Python file")
        return path.strip()

    # Older records can supply just the digest. Never guess among multiple matches.
    matches = [name for name in scripts
               if hashlib.sha256(archive.read(name)).hexdigest() == rules["source_code_actual_sha256"]]
    if len(matches) != 1:
        raise ValueError("The supplement references different bytes or ambiguous source code")
    return matches[0]


def compare_protocol_records(archive, supplement):
    spec_path = "experiment/model_spec.json"
    rules_path = "TEFED八项操作定义/07_已有分数计算规则.json"
    rules = json.loads(supplement.read(rules_path))
    code_path = source_code_member(archive, rules, spec_path)
    digests = {}
    for path, field in ((spec_path, "source_spec_actual_sha256"), (code_path, "source_code_actual_sha256")):
        digest = hashlib.sha256(archive.read(path)).hexdigest()
        if rules[field] != digest:
            raise ValueError(f"The supplement references different bytes for {path}")
        digests[path] = digest
    spec = json.loads(archive.read(spec_path))
    fields = ("native_detector_training", "physical_hardware_measurement")
    for source in (spec, rules):
        if any(type(source[field]) is not bool for field in fields):
            raise ValueError("Protocol flags must be JSON booleans")
    timing_path = "process/04_latency/protocol.json"
    timing = json.loads(archive.read(timing_path))
    return {"source_hashes_verified": digests,
            "archive": {"member": spec_path, **{field: spec[field] for field in fields}},
            "supplement": {"member": rules_path, **{field: rules[field] for field in fields}},
            "differing_fields": [field for field in fields if spec[field] != rules[field]],
            "request_timing_protocol": {"member": timing_path, **{key: timing[key] for key in
                                        ("execution_type", "clock_domain", "native_timing_executed")}}}


def audit(archive, *, include_resources=False):
    members = primary_members(csv_rows(archive, "analysis_memberships"))
    expected = reference_scores(csv_rows(archive, "scores_raw"), members)
    bindings = panel_bindings(csv_rows(archive, "evaluation_bindings", "data"), members)
    values = {}
    groups = defaultdict(dict)
    ground_truth = {}
    for r in checked_rows(csv_rows(archive, "prediction_index"), members):
        run, view = r["run_id"], r["view"]
        binding = bindings[r["context_id"], view]
        if any(binding[k] != r[k] for k in ("population_id", "GT_file", "GT_sha256", "n_GT", "n_classes")):
            raise ValueError(f"Prediction index differs from the evaluation panel for {run} {view}")
        identity = (r["GT_file"], r["GT_sha256"])
        if identity not in ground_truth:
            ground_truth[identity] = load_boxes(archive, *identity, predictions=False)
        gt = ground_truth[identity]
        det = load_boxes(archive, r["prediction_file"], r["prediction_sha256"], predictions=True)
        ids = gt.keys() | det.keys()
        result = evaluate_detection({i: gt.get(i, []) for i in ids}, {i: det.get(i, []) for i in ids})
        if result["num_ground_truth"] != 512 or int(r["n_GT"]) != 512:
            raise ValueError(f"Unexpected primary panel size for {run} {view}")
        for name, key in METRICS.items():
            row_key = (run, view, name)
            if row_key in values:
                raise ValueError(f"Duplicate prediction record for {row_key}")
            values[row_key] = result[key]
            groups[r["dataset"], r["method"], view, name][int(r["block_seed"])] = result[key]
    if values.keys() != expected.keys():
        raise ValueError("Incomplete round-300 primary comparison")
    differences = {key: abs(score - expected[key]) for key, score in values.items()}
    scores = [{"dataset": ds, "archive_method": method, "view": view, "metric": metric,
               "by_seed": dict(sorted(by_seed.items())), "mean": statistics.mean(by_seed.values()),
               "sample_sd": statistics.stdev(by_seed.values())}
              for (ds, method, view, metric), by_seed in sorted(groups.items())]
    spec = json.loads(archive.read("experiment/model_spec.json"))
    result = {"archive_model_spec": {key: spec[key] for key in
                                   ("data_type", "native_detector_training", "physical_hardware_measurement")},
            "runs": len(members), "panels_scored": len(values) // 3, "scores_compared": len(values),
            "max_absolute_difference": max(differences.values()),
            "discrepancies_over_1e-12": [{"run_id": k[0], "view": k[1], "metric": k[2],
                                          "computed": values[k], "archived": expected[k]}
                                         for k, diff in differences.items() if diff > 1e-12], "scores": scores}
    if include_resources:
        result["tomato_resource_table"] = tomato_resource_table(csv_rows(archive, "resource_raw"), members)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resources", action="store_true", help="Recompute the five resource columns in the main Tomato table")
    parser.add_argument("--operations", type=Path, help="Compare declarations in the November 3 operations supplement")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        comparison = None
        if args.operations is not None:
            with zipfile.ZipFile(args.operations) as supplement:
                comparison = compare_protocol_records(archive, supplement)
        result = audit(archive, include_resources=args.resources)
        if comparison is not None:
            result["protocol_record_comparison"] = comparison
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{result['scores_compared']} scores, maximum absolute difference {result['max_absolute_difference']:.12g}")
    if comparison is not None and comparison["differing_fields"]:
        print("Archive and supplement disagree on " + ", ".join(comparison["differing_fields"]))
    return int(bool(result["discrepancies_over_1e-12"]))


if __name__ == "__main__":
    raise SystemExit(main())

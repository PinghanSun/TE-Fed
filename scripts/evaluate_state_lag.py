"""Re-evaluate a completed TE-Fed state-lag run on its Hard images."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tefed import engine
from tefed.analysis import read_jsonl
from tefed.data import load_manifest
from tefed.evaluation_manifest import identity_sha256
from tefed.metrics import evaluate_jsonl


def response_terms(lag, matched):
    """Section S7.4 terms at the nominal lag, with S and V fixed to one."""
    if type(lag) is not int or lag < 0 or type(matched) is not bool:
        raise ValueError("Expected a nonnegative integer lag and a boolean matching switch")
    fraction = lag / (lag + 5)
    return {
        "matching_contribution": 0.35 * int(matched) / (1 + lag / 5),
        "shared_quality": 0.90 - 0.10 * fraction,
        "shared_risk": 0.015 * fraction,
    }


def _check_round(row, t, lag, state_key):
    source = max(0, t - lag)
    for key, expected in ((state_key, source), ("effective_reuse_lag", t - source)):
        # The engine omits the extra fields when the delay is disabled.
        if not lag and key not in row:
            continue
        if type(row.get(key)) is not int or row[key] != expected:
            raise ValueError(f"Inconsistent lag field {key} at round {t}")
    return source


def check_lag(run, checkpoint):
    """Bind the requested delay to the state actually logged for each selector."""
    cfg = checkpoint["config"]
    decision = cfg.get("decision", {})
    mode = decision.get("selection_mode", "matched")
    lag = decision.get("reuse_state_lag", 0)
    if (cfg["experiment"]["method"] != "tefed" or cfg.get("replay") or cfg.get("factorial")
            or decision.get("verification_route", "stored") != "stored"
            or mode not in {"independent", "matched"}):
        raise ValueError("Expected live TE-Fed training with stored-route verification")
    if type(lag) is not int or lag < 0 or (lag and mode != "matched"):
        raise ValueError("Only state-matched selection can use a positive lag")
    rows = read_jsonl(run / "rounds.jsonl")
    n = len(rows)
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if (not n or status["status"] != "completed" or status["completed_rounds"] != n
            or checkpoint["completed_rounds"] != n or checkpoint["round_index"] != n - 1
            or cfg["experiment"]["rounds"] != n):
        raise ValueError("Training log, status and final checkpoint must cover the same completed run")

    clients = set(checkpoint["states"])
    selections = delayed_selections = 0
    for t, row in enumerate(rows):
        source = _check_round(row, t, lag, "reuse_state_round")
        if (type(row["round_index"]) is not int or row["round_index"] != t
                or not clients or set(row["clients"]) != clients
                or set(row["reuse_selected_ids"]) != clients):
            raise ValueError(f"Inconsistent round or client identities at round {t}")
        requested = row.get("requested_reuse_lag", 0)
        if (type(requested) is not int or requested != lag
                or (lag and set(row.get("reuse_input_states", {})) != clients)):
            raise ValueError(f"Inconsistent lag at round {t}")
        count = sum(len(ids) for ids in row["reuse_selected_ids"].values())
        selections += count
        if source < t:
            delayed_selections += count

    # Stream the potentially large case audits. Each client must occur once per round.
    if mode == "matched":
        seen = set()
        with (run / "reuse_decisions.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                t, client = record["round_index"], record["client_id"]
                if (type(t) is not int or not 0 <= t < n or client not in clients
                        or (t, client) in seen):
                    raise ValueError("Unexpected or duplicate client-round selection")
                seen.add((t, client))
                source = _check_round(record, t, lag, "state_round_index")
                if lag and record["state"] != rows[source]["reuse_input_states"][client]:
                    raise ValueError(f"Selection state differs at round {t} for client {client}")
                selected = [entry["case_id"] for entry in record["audit"] if entry["reason"] == "selected"]
                if selected != rows[t]["reuse_selected_ids"][client]:
                    raise ValueError(f"Selected cases differ at round {t} for client {client}")
        if len(seen) != n * len(clients):
            raise ValueError("Missing client-round selections")
    return {"selection_mode": mode, "requested_lag": lag, "completed_rounds": n,
            "rounds_at_requested_lag": max(0, n - lag), "case_selections": selections,
            "case_selections_with_delayed_state": delayed_selections}


def evaluate(run, output, device="cpu"):
    run, output = Path(run), Path(output)
    if output.exists():
        raise FileExistsError(output)
    with (run / "final.pt").open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        model, router, checkpoint = engine.load_checkpoint(stream, device=device)
    lag = check_lag(run, checkpoint)
    cfg = deepcopy(checkpoint["config"])
    experiment = cfg["experiment"]
    manifest = load_manifest(experiment["manifest"], strict_files=False)
    engine.validate_manifest_config(cfg, manifest)
    calibration = json.loads((run / "calibration.json").read_text(encoding="utf-8"))
    original = json.loads((run / "predictions" / "evaluation_manifest.json").read_text(encoding="utf-8"))
    bindings = {"config_sha256": cfg, "manifest_sha256": manifest.as_dict(),
                "calibration_sha256": calibration, "frozen_states_sha256": checkpoint["states"]}
    for key, value in bindings.items():
        if identity_sha256(value) != original[key]:
            raise ValueError(f"Run and checkpoint differ for {key}")
    for key, component in (("sha256", model), ("router_sha256", router)):
        if identity_sha256(component.state_dict()) != original["model_identity"][key]:
            raise ValueError(f"Final model differs from the training export for {key}")

    # Keep the case-selection lag fixed at training time. Inference uses final states.
    experiment["device"] = device
    cfg.setdefault("evaluation", {})["views"] = ["hard"]
    if "hard_preset" in cfg["evaluation"]:
        raise ValueError("Use an unperturbed Hard view for the state-lag comparison")
    output.mkdir(parents=True, exist_ok=False)
    predictions = output / "predictions"
    metrics = engine.evaluate_model(model, router, manifest, checkpoint["states"], calibration,
                                    cfg, predictions)
    replay = evaluate_jsonl(manifest, predictions / "hard.jsonl", view="hard")
    if replay != metrics["hard"]:
        raise ValueError("AP replay differs from detector evaluation")
    engine.write_json(output / "metrics.json", metrics)
    # AP comes from this new Hard-view inference pass. S7.4 terms are reported separately.
    report = {
        "seed": experiment["seed"], "data_origin": manifest.metadata.get("data_origin"),
        "test_mode": experiment.get("test_mode", False), "checkpoint_sha256": checkpoint_hash,
        "training": lag, "device": device,
        "detector_evaluation": {"view": "hard", "replay_verified": True,
                                "metrics": {k: replay[k] for k in ("mAP50", "AP75", "mAP50_95")}},
        "analytical_terms": response_terms(lag["requested_lag"], lag["selection_mode"] == "matched"),
    }
    engine.write_json(output / "state_lag.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed training directory")
    parser.add_argument("--output", type=Path, required=True, help="New evaluation directory")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.run, args.output, args.device), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Rescore saved detector outputs and summarize errors at observed evaluations."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tefed.data import load_manifest
from tefed.metrics import AP_MIN_SCORE, _saved_view_targets, box_iou, evaluate_jsonl


def error_summary(targets, predictions, *, max_detections, score_floor):
    """Match by geometry before asking whether the class is correct."""
    if targets.keys() != predictions.keys():
        raise ValueError("Prediction and target identities differ")
    if not math.isfinite(score_floor) or not AP_MIN_SCORE <= score_floor <= 1:
        raise ValueError("Diagnostic score floor must be in [0.001, 1]")
    count = matched = correct = retained = 0
    residuals = []
    confusion = {}
    for uid, labels in targets.items():
        count += len(labels)
        candidates = sorted(predictions[uid], key=lambda x: -x["score"])[:max_detections]
        remaining = list(labels)
        for candidate in candidates:
            if candidate["score"] < score_floor:
                break
            retained += 1
            if not remaining:
                continue
            ious = box_iou(candidate["box"], [a["box"] for a in remaining])
            index = int(np.argmax(ious))
            if ious[index] < .5:
                continue
            target = remaining.pop(index)
            truth, predicted = str(target["class_id"]), str(candidate["class_id"])
            row = confusion.setdefault(truth, {})
            row[predicted] = row.get(predicted, 0) + 1
            matched += 1
            correct += int(truth == predicted)
            residuals.append(np.subtract(candidate["box"], target["box"]))
    return {
        "score_floor": score_floor, "match_iou": .5, "targets": count, "matches": matched,
        "unmatched_targets": count - matched, "unmatched_predictions": retained - matched,
        "matched_fraction": matched / count if count else None,
        "correct_class_given_match": correct / matched if matched else None,
        "confusion_counts": confusion,
        "class_distribution_given_match": {
            truth: {pred: n / sum(row.values()) for pred, n in row.items()}
            for truth, row in confusion.items()},
        "mean_absolute_xyxy_error": np.mean(np.abs(residuals), axis=0).tolist() if matched else None,
        "signed_xyxy_sample_sd": np.std(residuals, axis=0, ddof=1).tolist() if matched > 1 else None,
    }


def inspect_export(manifest, directory, view, score_floor):
    path = directory / "predictions" / f"{view}.jsonl"
    meta = json.loads(path.with_name("evaluation_manifest.json").read_text(encoding="utf-8"))
    # For each class and IoU threshold, AP averages the precision envelope at 101 recall levels.
    # Only the geometric error analysis uses the optional diagnostic score floor.
    metrics = evaluate_jsonl(manifest, path, view=view)
    saved = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))[view]
    if metrics != saved:
        raise ValueError(f"Recomputed AP differs from the saved evaluation in {directory}")
    labels = {r.id: [a.as_dict() for a in r.labels] for r in manifest.by_view(view)}
    targets = _saved_view_targets(manifest, path, view, labels, meta)
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if any(r.get("view") != view or r.get("coordinate_system") != "letterbox-normalized-xyxy"
           for r in rows):
        raise ValueError("An evaluated view with explicit letterbox coordinates is required")
    predictions = {str(r["id"]): r["predictions"] for r in rows}
    protocol = meta["views"][view]["transform"]
    return {"seed": meta["seed"], "model_identity": meta["model_identity"],
            "hard_preset": protocol.get("hard_preset"),
            "prediction_sha256": meta["prediction_files"][view]["sha256"],
            "transform_sha256": hashlib.sha256(json.dumps(
                protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
            "metrics": {key: metrics[key] for key in ("mAP50", "AP75", "mAP50_95")},
            "diagnostics": error_summary(targets, predictions, score_floor=score_floor,
                                         max_detections=meta["ap_protocol"]["max_detections_per_image"])}


def audit(manifest, root, view, score_floor):
    final = inspect_export(manifest, root, view, score_floor)
    history = root / "monitoring.jsonl"
    observations = []
    if history.exists():
        # Each observed round needs its own export. Intermediate plot values are display-only.
        previous = -1
        for line in history.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            t = record["round_index"]
            if type(t) is not int or t <= previous:
                raise ValueError("Monitoring indices must be nonnegative and strictly increasing")
            previous = t
            point = inspect_export(manifest, root / "monitoring" / f"round_{t:03d}", view, score_floor)
            if any(point[k] != final[k] for k in ("seed", "transform_sha256")):
                raise ValueError("Monitoring seed or transform differs from final evaluation")
            if any(record["metrics"][view][k] != v for k, v in point["metrics"].items()):
                raise ValueError("Monitoring scores disagree with the prediction export")
            observations.append({"round": t + 1, **point})
    return {"view": view, "data_origin": manifest.metadata.get("data_origin"),
            "interpolated": False, "monitoring": observations, "final": final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--view", default="hard", choices=("hard", "participating", "new-client", "unseen"))
    parser.add_argument("--score-floor", type=float, default=AP_MIN_SCORE, help="Diagnostic filter only")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest, strict_files=False)
    result = audit(manifest, args.run, args.view, args.score_floor)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

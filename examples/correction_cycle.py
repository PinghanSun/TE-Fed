"""A two-round correction example with fixed expert responses and measured RGB cues."""
import json

import numpy as np
import torch

from tefed import core
from tefed.cues import extract_cues
from tefed.engine import train_local
from tefed.model import RoutedYOLO, default_prototypes


BOX = [.25, .25, .75, .75]
ANCHOR = {"box": BOX, "posterior": [.9, .1]}
CALIBRATION = {"luminance_median": .5, "class_priors": {"0": {"aspect": 1.}}}


def square_sample(level):
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[16:48, 16:48] = level
    return {"rgb": rgb, "depth": None, "nir": None, "enabled_modalities": ["RGB"],
            "targets": [{"class_id": 0, "box": BOX}]}


def measure(sample, anchor, rgb_response):
    return extract_cues(sample, anchor, {"RGB": [rgb_response]}, [[ANCHOR]], CALIBRATION)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    np.random.seed(17)
    state = {"q": .8, "p": .7, "h": [.2] * 5}
    route = core.select_route([.45, .27, .18, .04, .03, .03])
    source = core.fuse_candidate(ANCHOR, {1: [ANCHOR]}, route["route"], route["weights"])
    source_cues = measure(square_sample(100), source, {"box": BOX, "posterior": [.1, .9]})
    candidate = core.qualify_candidate({**source, "cues": {**source_cues, "C": source["C"],
                                                           "AE": source["AE"]}}, state)
    descriptor = core.make_descriptor(candidate, source_cues["attrs"], source_cues["availability"],
                                      source_cues["rule_flags"], "client", "source", 0, state, b"example-key")
    scored = core.score_descriptors([descriptor], ["client"], default_prototypes(),
                                    {str(descriptor["pattern"]): .5})
    jobs = core.allocate_rendering(scored, budget=2)["allocations"]
    pool, decisions = [], {}
    for job, (case_id, level) in zip(jobs, (("matched", 103), ("dark", 15)), strict=True):
        d = job["descriptor"]
        sample = square_sample(level)
        cues = measure(sample, ANCHOR, ANCHOR)
        outputs = {head: ANCHOR for head in d["route"]}
        result = core.verify_case({"target_box": BOX, "attrs_measured": cues["attrs"], "geometry": cues["G"]},
                                  d, outputs, state_lookup={d["source_state_key"]: state})
        decisions[case_id] = result["reason"]
        if result["retained"]:
            pool.append({"id": case_id, "round": 0, "d": d, "fidelity": result["fidelity"], "sample": sample})
    if decisions != {"matched": "retained", "dark": "fidelity"}:
        raise RuntimeError(f"unexpected verification decisions: {decisions}")
    if core.select_reuse(pool, state, 0)["selected"]:
        raise RuntimeError("case selected in its creation round")
    selected, = core.select_reuse(pool, state, 1)["selected"]

    config = {"experiment": {"rounds": 2, "local_epochs": 1, "batch_size": 1},
              "model": {"architecture": "yolo26n.yaml", "classes": 2, "specialists": 5, "image_size": 64},
              "optimizer": {"amp": False, "learning_rate": .001},
              "loss": {"beta": .5, "gamma": 0., "rho": 0.}}
    model = RoutedYOLO(config)
    before = model.fusion.residual.weight.detach().clone()
    ledger = train_local(model, [{"kind": "correction", "sample": selected["sample"], "case": selected}],
                         config, round_id=1)
    exposure = ledger["case_presentations"][selected["id"]]
    if exposure["supervised_presentations"] != 1 or exposure["applied_step_ids"] != [0]:
        raise RuntimeError(f"correction update did not run: {exposure}")
    after = model.fusion.residual.weight.detach()
    if not torch.isfinite(after).all() or torch.equal(before, after):
        raise RuntimeError("input fusion weights did not receive a finite update")
    print(json.dumps({"source": candidate["disposition"], "verification": decisions,
                      "selected": selected["id"], "creation_round": 0, "reuse_round": 1,
                      "supervised_presentations": exposure["supervised_presentations"],
                      "applied_step_ids": exposure["applied_step_ids"]}))


if __name__ == "__main__":
    main()

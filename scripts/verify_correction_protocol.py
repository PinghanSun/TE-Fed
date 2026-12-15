"""Exhaustively compare bounded correction decisions with an independent specification."""
from fractions import Fraction
from itertools import combinations, product
from math import exp, isclose, log

from tefed import core


STATE = {"q": .8, "p": .8, "h": [.2] * 5}
BOX = [0., 0., 1., 1.]
ROUTE = [0, 1, 2]


def check(condition, counterexample):
    if not condition:
        raise AssertionError(counterexample)


def descriptor(attrs, source, weights=(.5, .3, .2), *, candidate_id=None, round_id=0):
    candidate = {"id": candidate_id or source, "disposition": "correction", "class_id": 0,
                 "route": ROUTE, "weights": weights}
    return core.make_descriptor(candidate, attrs, [1, 0, 1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0],
                                "client", source, round_id, STATE, "bounded-check")


def verify_candidates():
    count = 0
    dispositions = set()
    for weights in ((1/3, 1/3, 1/3), (.96, .02, .02)):
        entropy = -sum(w * log(w, 3) for w in weights)
        for values in product((None, 0., .5, 1.), repeat=5):
            cues = dict(zip(("C", "AE", "AM", "G", "S"), values))
            expected = "suppressed"
            if None not in values:
                confidence, agreement, _, geometry, _ = values
                disagreement = 1 - agreement + entropy
                score = sum(a * v for a, v in zip((.22, .24, .16, .21, .24), values)) - .08 * disagreement
                # At this receiving state the fixed threshold is .72 + 0 - .004 + .002.
                if score >= .718:
                    expected = "qualified"
                elif disagreement >= .35 and confidence >= .5 and geometry >= .5:
                    expected = "correction"
            actual = core.qualify_candidate({"route": ROUTE, "weights": weights, "class_id": 0,
                                             "id": "candidate", "cues": cues}, STATE)
            label = (weights, values, expected, actual["disposition"])
            check(actual["disposition"] == expected, label)
            try:
                core.make_descriptor(actual, [.5] * 8, [1] * 8, [1] * 5,
                                     "client", "source", 0, STATE, "bounded-check")
                encoded = True
            except ValueError:
                encoded = False
            check(encoded == (expected == "correction"), label)
            dispositions.add(expected)
            count += 1
    check(dispositions == {"qualified", "correction", "suppressed"}, dispositions)
    return count


def expected_verification(responses, weights, geometry, measurement):
    available = [i for i, value in enumerate(responses) if value in ("source", "other")]
    mass = sum(weights[i] for i in available)
    if mass < 80:
        return "coverage", None
    p = Fraction(sum(weights[i] * (3 if responses[i] == "source" else 1)
                     for i in available), 4 * mass)
    if 2 * p - 1 < Fraction(5, 100):
        return "margin", p
    # Both available boxes equal exactly half the target. Their pairwise IoU is one.
    pairs = list(combinations(range(3), 2))
    agreeing = sum(weights[i] * weights[j] for i, j in pairs
                   if i in available and j in available and responses[i] == responses[j])
    if Fraction(agreeing, sum(weights[i] * weights[j] for i, j in pairs)) < Fraction(65, 100):
        return "agreement", p
    if geometry is None:
        return "undefined_geometry", p
    if geometry < .60:
        return "geometry", p
    if measurement is None:
        return "undefined_active_measurement", p
    return ("retained" if measurement == .5 else "fidelity"), p


def verify_responses():
    inputs = {
        "source": {"box": [0, 0, .5, 1], "posterior": [.75, .25]},
        "other": {"box": [0, 0, .5, 1], "posterior": [.25, .75]},
        "miss": {"box": [0, 0, .49, 1], "posterior": [.75, .25]},
        "nonfinite": {"box": BOX, "posterior": [float("nan"), .25]},
        "absent": None,
    }
    attrs = [0., 0., 0., .5, 0., 0., 0., 0.]
    count = 0
    reasons = set()
    for weights in ((50, 30, 20), (70, 10, 20), (50, 45, 5)):
        d = descriptor(attrs, "source", [w / 100 for w in weights])
        for responses in product(inputs, repeat=3):
            outputs = {head: inputs[value] for head, value in zip(ROUTE, responses)}
            outputs[5] = inputs["source"]
            for geometry, measurement in product((None, .59, .60), (None, 0., .5)):
                variant = {"target_box": BOX, "geometry": geometry,
                           "attrs_measured": [None, None, None, measurement, None, None, None, None]}
                result = core.verify_case(variant, d, outputs)
                reason, p = expected_verification(responses, weights, geometry, measurement)
                label = (weights, responses, geometry, measurement, reason, result)
                check(result["reason"] == reason and result["retained"] == (reason == "retained"), label)
                check(result["first_failed_gate"] == {"retained": None, "undefined_geometry": "geometry",
                      "undefined_active_measurement": "fidelity"}.get(reason, reason), label)
                if p is None:
                    check(result["posterior"] is None, label)
                else:
                    check(isclose(result["posterior"][0], float(p), abs_tol=1e-12), label)
                reasons.add(reason)
                count += 1
    check(len(reasons) == 8, reasons)
    return count


def reuse_inputs():
    # Two sizes, two occlusion bins, repeated patterns and a repeated source.
    variants = [(.21,.16,.20), (.21,.16,.20), (.21,.16,.20), (.21,.36,.20),
                (.46,.16,.20), (.46,.36,.20), (.21,.16,.39), (.21,.36,.39), (.95,.95,.95)]
    cases = []
    for i, (size, occlusion, light) in enumerate(variants):
        source = str(1 if i == 3 else i)
        round_id = int(i == 7)
        d = descriptor([size, 0., occlusion, light, 0., 0., 0., 0.], source,
                       candidate_id=str(i), round_id=round_id)
        d["priority"] = .4 + .1 * (i % 2)
        cases.append({"id": str(i), "d": d, "round": round_id, "fidelity": (.70, .85, 1.)[i % 3]})
    return cases


def reference_scores(cases, concentrated):
    # Evaluate the three active rows of the fixed state adapter for each receiving state.
    rows = ((.0617,.1218,.0845,.0199,.2618,.0376,.0526,.0939),
            (.0377,.0238,.0405,.0070,.5859,.0657,.0254,.0440),
            (.0425,.0539,.0509,.6261,.0198,.0180,.0167,.0498))
    h = [1., 0., 0., 0., 0.] if concentrated else [.2] * 5
    x = [.2, .2, *h]
    demand = [bias + sum(w * v for w, v in zip(row, x)) for bias, *row in rows]
    specialist = [.05 + .75*h[0], .04 + .8*h[1], .04 + .8*h[2],
                  .04 + .8*h[3], .06 + .7*h[4]]
    mass = [exp(2 * z) for z in specialist]
    overlap = sum(mass[:2]) / sum(mass)
    scores = {}
    for case in cases:
        attrs = case["d"]["attrs"]
        distance = sum(abs(attrs[i] - v) for i, v in zip((0, 2, 3), demand))
        scores[case["id"]] = .65 * exp(-distance / (.75 + 1e-8)) + .25 * overlap + .1 * case["fidelity"]
    return scores


def verify_reuse():
    cases = reuse_inputs()
    count = 0
    exclusions = set()
    for concentrated in (False, True):
        state = {**STATE, "h": [1., 0., 0., 0., 0.]} if concentrated else STATE
        scores = reference_scores(cases, concentrated)
        for case in cases:
            actual = core.case_compatibility(case, state)["compatibility"]
            check(isclose(actual, scores[case["id"]], abs_tol=1e-12), (case["id"], actual, scores))
        for mask in range(1 << len(cases)):
            pool = [c for i, c in enumerate(cases) if mask & (1 << i)]
            for t in (0, 1, 2):
                ranked = sorted((c for c in pool if c["round"] < t and scores[c["id"]] >= .55),
                                key=lambda c: (-scores[c["id"]], -c["fidelity"], -c["d"]["priority"], c["id"]))
                reasons = {c["id"]: ("not_yet_eligible" if c["round"] >= t else "compatibility_gate")
                           for c in pool}
                chosen = []
                for case in ranked:
                    prior = [c["d"] for c in chosen]
                    d = case["d"]
                    if len(chosen) == 6:
                        reason = "reuse_cap"
                    elif sum(p["pattern"] == d["pattern"] for p in prior) >= 2:
                        reason = "pattern_diversity"
                    elif any(p["source"] == d["source"] for p in prior):
                        reason = "source_diversity"
                    else:
                        reason = "selected"
                        chosen.append(case)
                    reasons[case["id"]] = reason
                result = core.select_reuse(list(reversed(pool)), state, t)
                check([c["id"] for c in result["selected"]] == [c["id"] for c in chosen],
                      (concentrated, mask, t, result))
                audit = result["audit"]
                check(len(audit) == len(pool) and {row["case_id"]: row["reason"] for row in audit} == reasons, audit)
                check([row["case_id"] for row in audit if "rank" in row] == [c["id"] for c in ranked], audit)
                check([row["case_id"] for row in audit if row["reason"] == "selected"] ==
                      [c["id"] for c in chosen], audit)
                exclusions.update(row["reason"] for row in audit)
                count += 1
    check(exclusions == {"selected", "not_yet_eligible", "compatibility_gate", "pattern_diversity",
                         "source_diversity", "reuse_cap"}, exclusions)
    return count


if __name__ == "__main__":
    print(f"Candidate decisions: {verify_candidates()}")
    print(f"Verification decisions: {verify_responses()}")
    print(f"Reuse decisions: {verify_reuse()}")

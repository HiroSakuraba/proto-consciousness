"""Five successive lesions with shared fuel, replenishment and controller history."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from random import Random
from statistics import mean

from .second_lesion_study import (
    Body, Controller, DEMAND, Layout, LOAD, OPTIONAL_DRAW, PORT_RESERVE, PRELUDE, SOURCE, WIDTHS, outcome,
)
from .split_evidence_study import cluster_interval

LESIONS = 5
WINDOW = 64
FLIP = 0.85
HISTORY_FLIP = 0.80
POLICIES = ("detour", "bridge_then_detour", "paid_probe", "history_probe", "oracle")


def schedule(seed: int) -> list[tuple[bool, float]]:
    rng = Random(seed + 77591)
    cut = bool(rng.randrange(2))
    cases = []
    for _ in range(LESIONS):
        cases.append((cut, rng.random()))
        if rng.random() < FLIP:
            cut = not cut
    return cases


def update_cut_belief(prior: float, continuity: bool | None) -> float:
    if continuity is None:
        return prior
    # Conditional on a reply, eight correct reports for every one incorrect.
    cut_likelihood, open_likelihood = (1, 8) if continuity else (8, 1)
    return prior * cut_likelihood / (prior * cut_likelihood + (1 - prior) * open_likelihood)


def apply_lesion(body: Body, cut: bool) -> float:
    """Shear the service interface, draining the isolated in-flight fuel."""
    spilled = sum(sum(fuel.values()) for fuel in body.transit.values())
    body.transit.clear()
    body.requests.clear()
    body.selected = None
    body.probe_at = None
    body.bridge_ready = None
    if LOAD in body.graph.neighbors[SOURCE]:
        body.graph.remove(SOURCE, LOAD)
    body.built = False
    near = body.layout.lanes["near"][-2:]
    if near[1] in body.graph.neighbors[near[0]]:
        body.graph.remove(*near)
    backup = body.layout.lanes["backup"][-3:-1]
    connected = backup[1] in body.graph.neighbors[backup[0]]
    if cut and connected:
        body.graph.remove(*backup)
    elif not cut and not connected:
        body.graph.add(*backup)
    return spilled


def run_trial(seed: int, width: int, policy: str) -> dict:
    body = Body(Layout.make(seed, width), supply=135.0)
    body.optional_stock = OPTIONAL_DRAW * (PRELUDE + LESIONS * WINDOW)
    body.convertible = 6.0
    body.initial_energy = body.stored_energy()
    bank = 2 * PORT_RESERVE * (LESIONS - 1)
    initial_total = body.initial_energy + bank
    for _ in range(PRELUDE):
        body.advance()
    results = []
    belief = 0.5
    for index, (cut, draw) in enumerate(schedule(seed)):
        body.layout = replace(body.layout, probe_draw=draw)
        starting_supply = body.supply
        starting_port_bank = bank
        # Refill depleted ports only. Unused energy remains in the common bank.
        for port, remaining in enumerate(body.ports):
            transfer = min(bank, PORT_RESERVE - remaining)
            body.ports[port] += transfer
            bank -= transfer
        drained = apply_lesion(body, cut)
        prior = HISTORY_FLIP + (1 - 2 * HISTORY_FLIP) * belief if policy == "history_probe" else 0.5
        belief = prior
        probing = policy in ("paid_probe", "history_probe")
        mode = "bridge_then_detour" if policy == "oracle" and cut else "detour" if policy == "oracle" else policy
        controller = Controller(mode=mode if not probing else "detour")
        first = body.tick
        # The broken service interface produces an identical dry receipt before any intervention.
        body.advance()
        body.rows[-1]["costs"]["spill"] += drained
        used_reply = None
        for offset in range(1, WINDOW):
            last = body.rows[-1]
            received = sum(last["received"].values())
            request, scout, _ = controller.act(body.tick, received, None)
            if probing and offset == 3:
                used_reply = last["probe_reading"]
                belief = update_cut_belief(prior, used_reply)
                scout = belief > 0.60
            if probing and offset == 9 and received < 0.90 * DEMAND and not controller.bridge_requested:
                scout = True
            if probing and scout:
                controller.bridge_requested = True
            body.advance(request=request, scout=scout, probe=probing and offset == 1)
        rows = body.rows[first:]
        result = outcome(rows)
        result.update({"lesion": index + 1, "backup_cut": cut, "prior_cut": prior if probing else None,
                       "posterior_cut": belief if probing else None, "reply": used_reply,
                       "initial_dry_receipt": not rows[0]["received"],
                       "scout_ticks": [step + 1 for step, row in enumerate(rows) if row["scout"]],
                       "retirement_ticks": [step + 1 for step in range(1, WINDOW)
                                            if rows[step - 1]["bridge_built"] and not rows[step]["bridge_built"]],
                       "starting_supply": starting_supply, "ending_supply": body.supply,
                       "port_refill": starting_port_bank - bank, "ending_port_bank": bank})
        results.append(result)
    spent = sum(row["service"] + row["optional"] + sum(row["costs"].values()) for row in body.rows)
    return {"seed": seed, "width": width, "policy": policy, "initial_total": initial_total,
            "lesions": results, "net": sum(row["net"] for row in results),
            "energy_error": abs(initial_total - body.stored_energy() - bank - spent)}


def compare(cases: list[dict], policy: str, baseline: str, lesion: int | None = None) -> dict:
    paired = {}
    for row in cases:
        score = row["net"] if lesion is None else row["lesions"][lesion]["net"]
        paired.setdefault(row["seed"], {}).setdefault(row["width"], {})[row["policy"]] = score
    deltas = [mean(scores[policy] - scores[baseline] for scores in widths.values()) for widths in paired.values()]
    return {"gain": mean(deltas), "interval_95": cluster_interval(deltas)}


def study(seeds: int, start: int) -> dict:
    cases = [run_trial(seed, width, policy) for seed in range(start, start + seeds)
             for width in WIDTHS for policy in POLICIES]
    summaries = {}
    for policy in POLICIES:
        runs = [case for case in cases if case["policy"] == policy]
        summaries[policy] = {"mean_total_net": mean(case["net"] for case in runs),
                             "by_lesion": [{"mean_net": mean(case["lesions"][index]["net"] for case in runs),
                                            "timely": sum(case["lesions"][index]["recovered_by_deadline"] for case in runs)}
                                           for index in range(LESIONS)]}
    return {"study": "repeated_lesion", "seeds": seeds, "start": start, "widths": WIDTHS, "window": WINDOW,
            "actual_flip_probability": FLIP, "history_flip_assumption": HISTORY_FLIP,
            "max_energy_error": max(case["energy_error"] for case in cases), "summary": summaries,
            "vs_bridge_fallback": {policy: compare(cases, policy, "bridge_then_detour") for policy in POLICIES
                                   if policy != "bridge_then_detour"},
            "history_vs_paid": compare(cases, "history_probe", "paid_probe"),
            "history_vs_paid_by_lesion": [compare(cases, "history_probe", "paid_probe", i) for i in range(LESIONS)],
            "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--start", type=int, default=1200)
    args = parser.parse_args()
    if args.seeds < 1 or args.start < 0:
        parser.error("use a positive seed count and a nonnegative starting seed")
    print(json.dumps(study(args.seeds, args.start), allow_nan=False))


if __name__ == "__main__":
    main()

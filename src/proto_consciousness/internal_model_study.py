"""Fork matched worlds to separate model quality, delivery, and decision value."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import product
import json
from math import log
from random import Random
from statistics import mean

from .embodied_study import SIZE as BASE_SIZE
from .epistemic_tissue_study import (
    ACTIONS, CAUSES, PAUSE_COST, PAUSE_TICKS, ActionModel, SensorTissue, normalize, trend_bin,
)
from .front_study import WIDTH, SheetNetwork, sheet_links
from .long_range_study import SIZE
from .split_evidence_study import cluster_interval
from .tissue import NODE_ALARM, PREPARE_COST, REGION_SIZE, Metabolism, Physiology
from .valence_field import DEFAULT_STRESS_COUPLING
from .vesicles import IntakeRule, VesicleChannel, VesicleRule

SMALL = 128
FORK = 9
DEADLINE = 33
STOP = 44
RESPONSES = ("none", "prepare", "curtail", "both")
TRANSPORTS = ("ordinary", "guaranteed")
OPTIONAL_WORK_WEIGHT = 0.15
REQUEST = "fork_request"
REPLY = "fork_reading"


@dataclass
class DeliveryControl(VesicleChannel):
    """Remove encounter loss only. Delay, affordability, TTL and cost stay physical."""

    def release(self, *args, **kwargs):
        token = super().release(*args, **kwargs)
        if token is not None:
            self.pending[token] = replace(self.pending[token], encountered=True)
        return token


@dataclass
class Reply:
    """Latch a single transaction's first timely reading."""

    token: int | None = None
    reading: int = 0
    arrived: int | None = None
    late: int | None = None

    def accept(self, token: int, reading: int, tick: int, deadline: int = DEADLINE) -> bool:
        if self.token is None or token != self.token or self.arrived is not None or self.late is not None:
            return False
        if tick > deadline:
            self.late = tick
            return False
        self.reading = reading
        self.arrived = tick
        return True


@dataclass(frozen=True)
class Inputs:
    local_inlet: float
    witness_inlet: float
    background: float
    optional: float
    essential: float
    local_noise: float
    remote_noise: float


@dataclass
class Snapshot:
    body: SensorTissue
    inputs: tuple[Inputs, ...]
    history: tuple[tuple[float, float], ...]
    cue: int
    extra_work: float


def make_snapshot(size: int, separation: int, seed: int, extra_work: float) -> Snapshot:
    site = size // 2 + WIDTH + Random(seed + 991).randrange(10, 21)
    witness = site - separation * WIDTH
    if not 0 <= witness < size // 2 <= site < size:
        raise ValueError("sites must be in different sheets")
    body = SensorTissue(
        SheetNetwork(size, sheet_links(size)), 1, False, site=site, witness=witness,
        # Tissue scales the supplied base-size source to the active sheet.
        source=BASE_SIZE * 0.38 * STOP,
        physiology=Physiology(metabolism=Metabolism()), stress_coupling=DEFAULT_STRESS_COUPLING,
        channel=VesicleChannel(seed + 1301, VesicleRule(ttl=28)), intake=IntakeRule(),
        wave_seed=seed + 211,
    )
    rng = Random(seed + 6053)
    sensor = Random(seed + 8871)
    inputs = tuple(Inputs(
        rng.uniform(0.11, 0.18), rng.uniform(0.10, 0.19), rng.uniform(0.10, 0.20),
        rng.uniform(0.25, 0.36), rng.uniform(0.10, 0.18),
        sensor.gauss(0, 0.08), sensor.gauss(0, 0.024),
    ) for _ in range(STOP))
    snapshot = Snapshot(body, inputs, (), 1, extra_work)
    history = []
    for _ in range(FORK):
        advance(snapshot, body, "sham")
        history.append((body.node_reserves[site], body.intake_readings[site]))
    snapshot.history = tuple(history)
    snapshot.cue = trend_bin(history[-1][0] - history[-2][0] + inputs[FORK - 1].local_noise)
    return snapshot


def advance(snapshot: Snapshot, body: SensorTissue, cause: str, *,
            curtail: bool = False) -> tuple[float, float, float]:
    tick = body.tick
    sample = snapshot.inputs[tick]
    outside = tick >= FORK and cause in ("external", "mixed")
    inside = tick >= FORK and cause in ("internal", "mixed")
    body.inflow_local[body.site] = sample.local_inlet * (0.16 if outside else 1)
    body.inflow_local[body.witness] = sample.witness_inlet * (0.38 if outside else 1)
    # The inlet restriction also affects immediate supply neighbors.
    for node in body.baseline_contacts[body.site]:
        body.inflow_local[node] = (2.3 / REGION_SIZE) * (0.35 if outside else 1)
    body.apply_load(body.site, sample.background + (sample.optional if inside and not curtail else 0))
    offered = sample.essential + (snapshot.extra_work if tick >= DEADLINE else 0)
    delivered = offered - body.apply_load(body.site, offered)
    body.advance()
    return delivered, offered, sample.optional if inside and curtail else 0.0


def fold_messages(snapshot: Snapshot, body: SensorTissue, reply: Reply) -> None:
    offers = tuple(body.channel.received.items())
    body.channel.received.clear()
    for token, (offer, _) in offers:
        if offer.signal == (REQUEST, "") and offer.recipient == body.witness:
            measured = body.intake_readings[body.witness] + snapshot.inputs[body.tick - 1].remote_noise
            reading = 1 if measured < 0.075 else 2
            body.channel.release(body, body.witness, body.site, (REPLY, f"{token}:{reading}"), 0.0)
        elif offer.signal is not None and offer.signal[0] == REPLY and offer.source == body.witness:
            reference, reading = map(int, offer.signal[1].split(":"))
            reply.accept(reference, reading, body.tick)


def response_outcome(snapshot: Snapshot, body: SensorTissue, cause: str,
                     response: str, transaction: Reply, paused: float, probe_fee: float) -> dict:
    curtail = response in ("curtail", "both") and body.pay_at(body.site, PAUSE_COST)
    # Offer preparation as a paid intervention, even when baseline forecasts
    # would decline it. It uses the same prepared physiology and affordability.
    prepared = response in ("prepare", "both") and body.pay_at(body.site, PREPARE_COST)
    if prepared:
        body.prepared.add(body.site)
    delivered = offered = response_paused = 0.0
    while body.tick < STOP:
        service, demand, optional = advance(snapshot, body, cause, curtail=curtail)
        delivered += service
        offered += demand
        response_paused += optional
        fold_messages(snapshot, body, transaction)
    channel_cost = body.channel.release_energy + body.channel.unpack_energy
    energy = channel_cost + probe_fee + PAUSE_COST * curtail + PREPARE_COST * prepared
    optional = paused + response_paused
    return {
        "delivered": delivered, "offered": offered, "energy": energy, "optional_deferred": optional,
        "utility": delivered - energy - OPTIONAL_WORK_WEIGHT * optional,
        "energy_error": body.energy_error, "late_reply_tick": transaction.late,
    }


def fork(snapshot: Snapshot, cause: str, action: str, transport: str) -> dict:
    body = deepcopy(snapshot.body)
    if transport == "guaranteed":
        body.channel = DeliveryControl(body.channel.seed, body.channel.rule)
    initial_reserve = body.node_reserves[body.site]
    pause = action == "pause_work" and body.pay_at(body.site, PAUSE_COST)
    reply = Reply()
    if action == "probe_remote":
        reply.token = body.channel.release(body, body.site, body.witness, (REQUEST, ""), 0.0)
    paused = trend = 0.0
    trajectory = []
    while body.tick < DEADLINE:
        tick = body.tick
        _, _, optional = advance(snapshot, body, cause, curtail=pause and tick < FORK + PAUSE_TICKS)
        paused += optional
        if body.tick == FORK + PAUSE_TICKS:
            trend = (body.node_reserves[body.site] - initial_reserve) / PAUSE_TICKS
            trend += snapshot.inputs[tick].local_noise
        fold_messages(snapshot, body, reply)
        trajectory.append((body.intake_readings[body.site], body.node_reserves[body.site]))
    probe_fee = PAUSE_COST if pause else 0.0
    return {
        "cause": cause, "action": action, "cue": snapshot.cue,
        "outcome": 3 * trend_bin(trend) + reply.reading,
        "probe_energy": body.channel.release_energy + body.channel.unpack_energy + probe_fee,
        "paused_work": paused, "pause_taken": pause, "read_tick": reply.arrived,
        "request_sent": reply.token is not None, "trajectory": trajectory,
        "responses": {response: response_outcome(snapshot, deepcopy(body), cause, response,
                                                 replace(reply), paused, probe_fee)
                      for response in RESPONSES},
    }


def sample_case(args: tuple) -> dict:
    size, separation, seed, extra_work = args
    snapshot = make_snapshot(size, separation, seed, extra_work)
    ordinary = [fork(snapshot, cause, action, "ordinary") for cause, action in product(CAUSES, ACTIONS)]
    # No packet is sent by the other two interventions, so those forks are shared.
    guaranteed = [fork(snapshot, row["cause"], row["action"], "guaranteed")
                  if row["action"] == "probe_remote" else row for row in ordinary]
    return {
        "size": size, "separation": separation, "seed": seed, "workload": extra_work,
        "history": snapshot.history, "ordinary": ordinary, "guaranteed": guaranteed,
    }


@dataclass
class FactoredEvidence:
    """Pool physical trend and payload trials separately from the delivery channel."""

    table: ActionModel
    local: Counter = field(default_factory=Counter)
    payload: Counter = field(default_factory=Counter)
    traffic: Counter = field(default_factory=Counter)

    @classmethod
    def fit(cls, cases: list[dict], transport: str) -> FactoredEvidence:
        rows = [row for case in cases for row in case[transport]]
        model = cls(ActionModel.fit(rows))
        for row in rows:
            trend, remote = divmod(row["outcome"], 3)
            model.local[row["cause"], row["action"], trend] += 1
            if row["action"] == "probe_remote":
                model.traffic[bool(remote)] += 1
                if remote:
                    model.payload[row["cause"], remote] += 1
        return model

    def prior(self, cue: int) -> tuple:
        return self.table.prior(cue)

    def likelihood(self, cause: str, action: str, cue: int, outcome: int) -> float:
        trend, remote = divmod(outcome, 3)
        trend_p = (0.5 + self.local[cause, action, trend]) / (
            1.5 + sum(self.local[cause, action, t] for t in range(3))
        )
        if action != "probe_remote":
            return trend_p if not remote else 0.0
        delivered = (0.5 + self.traffic[True]) / (1 + self.traffic.total())
        if not remote:
            return trend_p * (1 - delivered)
        return trend_p * delivered * (0.5 + self.payload[cause, remote]) / (
            1 + self.payload[cause, 1] + self.payload[cause, 2]
        )


def predict(model, prior: tuple, action: str, cue: int, outcome: int) -> tuple:
    weights = tuple(p * model.likelihood(cause, action, cue, outcome)
                    for p, cause in zip(prior, CAUSES, strict=True))
    probability = sum(weights)
    return probability, normalize(weights) if probability else prior


def estimated_utility(rows: list[dict]) -> dict:
    return {(cause, action, response): mean(
        row["responses"][response]["utility"] for row in rows
        if row["cause"] == cause and row["action"] == action
    ) for cause, action, response in product(CAUSES, ACTIONS, RESPONSES)}


def best_response(utility: dict, posterior: tuple, action: str) -> tuple:
    return max(((response, sum(p * utility[cause, action, response]
                               for cause, p in zip(CAUSES, posterior, strict=True)))
                for response in RESPONSES), key=lambda option: option[1])


def choose_action(model, utility: dict, prior: tuple, cue: int) -> str:
    scores = {}
    for action in ACTIONS:
        scores[action] = sum(
            probability * best_response(utility, posterior, action)[1]
            for probability, posterior in (predict(model, prior, action, cue, o) for o in range(9))
        )
    return max(scores, key=scores.get)


def evaluate_case(case: dict, models: dict, utilities: dict) -> list[dict]:
    results = []
    for transport in TRANSPORTS:
        rows = {(row["cause"], row["action"]): row for row in case[transport]}
        utility = utilities[transport]
        table, factored = models[transport]
        fixed_response = best_response(utility, (0.25,) * len(CAUSES), "wait")[0]
        for cause in CAUSES:
            true_state = tuple(float(c == cause) for c in CAUSES)
            informed = max(ACTIONS, key=lambda action: best_response(utility, true_state, action)[1])
            plans = [
                ("idle", "wait", "none", None),
                ("fixed", "wait", fixed_response, None),
                ("cause_informed", informed, best_response(utility, true_state, informed)[0], None),
                ("random", Random(case["seed"] + 1933).choice(ACTIONS), None, factored),
                ("always_probe", "probe_remote", None, factored),
                ("passive_model", "wait", None, factored),
                ("lookup", None, None, table),
                ("factored", None, None, factored),
            ]
            cue = rows[cause, "wait"]["cue"]
            for policy, action, response, model in plans:
                prediction = None
                if model is not None:
                    prior = model.prior(cue)
                    if action is None:
                        action = choose_action(model, utility, prior, cue)
                    row = rows[cause, action]
                    probability, posterior = predict(model, prior, action, cue, row["outcome"])
                    response = best_response(utility, posterior, action)[0]
                    prediction = {
                        "brier": sum((p - target)**2 for p, target in zip(posterior, true_state, strict=True)),
                        "observation_nll": -log(max(probability, 1e-12)),
                        "correct": CAUSES[max(range(len(CAUSES)), key=posterior.__getitem__)] == cause
                        if max(posterior) >= 0.45 else None,
                    }
                row = rows[cause, action]
                results.append({"seed": case["seed"], "cause": cause, "transport": transport,
                                "policy": policy, "action": action, "response": response,
                                "read_tick": row["read_tick"], "prediction": prediction,
                                **row["responses"][response]})
    return results


def group_summary(results: list[dict]) -> dict:
    summary = {}
    for transport in TRANSPORTS:
        summary[transport] = {}
        for policy in sorted({row["policy"] for row in results}):
            rows = [row for row in results if row["transport"] == transport and row["policy"] == policy]
            predictions = [row["prediction"] for row in rows if row["prediction"] is not None]
            summary[transport][policy] = {
                "trials": len(rows), "utility": mean(row["utility"] for row in rows),
                "essential_fraction": sum(row["delivered"] for row in rows) / sum(row["offered"] for row in rows),
                "action_energy": mean(row["energy"] for row in rows),
                "optional_deferred": mean(row["optional_deferred"] for row in rows),
                "probe_attempts": sum(row["action"] == "probe_remote" for row in rows),
                "timely_replies": sum(row["read_tick"] is not None for row in rows),
                "actions": dict(Counter(row["action"] for row in rows)),
                "brier": mean(row["brier"] for row in predictions) if predictions else None,
                "observation_nll": mean(row["observation_nll"] for row in predictions) if predictions else None,
                "correct": sum(row["correct"] is True for row in predictions),
                "wrong": sum(row["correct"] is False for row in predictions),
            }
    return summary


def forecast_summary(cases: list[dict], models: dict) -> dict:
    """Score forecasts on the same forced action forks regardless of policy selection."""
    output = {}
    for transport in TRANSPORTS:
        output[transport] = {}
        for name, model in zip(("lookup", "factored"), models[transport], strict=True):
            scores = []
            for case in cases:
                for row in case[transport]:
                    prior = model.prior(row["cue"])
                    probability, posterior = predict(model, prior, row["action"], row["cue"], row["outcome"])
                    scores.append((-log(max(probability, 1e-12)), sum(
                        (p - (cause == row["cause"]))**2 for cause, p in zip(CAUSES, posterior, strict=True)
                    )))
            output[transport][name] = {"forks": len(scores), "observation_nll": mean(s[0] for s in scores),
                                       "brier": mean(s[1] for s in scores)}
    return output


def diagnostic_checks(cases: list[dict], decisions: list[dict]) -> dict:
    """Measure physical fork effects, transport losses, and paired decision headroom."""
    effects, delivery, differences = {}, {}, {}
    for cause in CAUSES:
        pairs = []
        for case in cases:
            rows = {(row["cause"], row["action"]): row for row in case["ordinary"]}
            pairs.append((rows[cause, "wait"], rows[cause, "pause_work"]))
        effects[cause] = {
            "mean_pause_reserve_delta_at_tick_13": mean(
                pause["trajectory"][PAUSE_TICKS - 1][1] - wait["trajectory"][PAUSE_TICKS - 1][1]
                for wait, pause in pairs
            ),
            "mean_inlet_at_tick_13": mean(wait["trajectory"][PAUSE_TICKS - 1][0] for wait, _ in pairs),
            "mean_optional_deferred_by_probe": mean(pause["paused_work"] for _, pause in pairs),
        }
    joints = [
        (ordinary, alternate)
        for case in cases
        for ordinary, alternate in zip(case["ordinary"], case["guaranteed"], strict=True)
        if ordinary["action"] == "probe_remote"
    ]
    shared_timely = [(a, b) for a, b in joints if a["read_tick"] is not None and b["read_tick"] is not None]
    for arm, index in (("ordinary", 0), ("guaranteed", 1)):
        probes = [pair[index] for pair in joints]
        delivery[arm] = {
            "attempts": len(probes),
            "launched": sum(row["request_sent"] for row in probes),
            "timely": sum(row["read_tick"] is not None for row in probes),
            "late": sum(row["responses"]["none"]["late_reply_tick"] is not None for row in probes),
            "payload_matches_when_both_timely": sum(
                a["outcome"] % 3 == b["outcome"] % 3 and a["read_tick"] == b["read_tick"]
                for a, b in shared_timely
            ),
            "both_timely": len(shared_timely),
        }
        matched = {(row["seed"], row["cause"], row["policy"]): row["utility"]
                   for row in decisions if row["transport"] == arm}
        for policy in ("cause_informed", "lookup", "factored"):
            deltas = [
                mean(matched[case["seed"], cause, policy] - matched[case["seed"], cause, "fixed"]
                     for cause in CAUSES)
                for case in cases
            ]
            differences[arm, policy] = {
                "independent_seeds": len(deltas), "mean": mean(deltas),
                "seed_bootstrap_95pct": cluster_interval(deltas),
            }
    return {"physical_effects": effects, "transport": delivery, "utility_vs_fixed": {
        arm: {policy: value for (mode, policy), value in differences.items() if mode == arm}
        for arm in TRANSPORTS
    }}


def run_study(size: int, seeds: int, start_seed: int, development: int, jobs: int,
              extra_work: float) -> list[dict]:
    groups = [(size, 2)] if size == SMALL else [(size, distance) for distance in (4, 28)]
    with ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext() as pool:
        output = []
        for body_size, distance in groups:
            cases = [(body_size, distance, seed, extra_work)
                     for seed in (*range(development), *range(start_seed, start_seed + seeds))]
            raw = list(pool.map(sample_case, cases)) if pool else list(map(sample_case, cases))
            train, held_out = raw[:development], raw[development:]
            models, utilities = {}, {}
            for transport in TRANSPORTS:
                rows = [row for case in train for row in case[transport]]
                models[transport] = (ActionModel.fit(rows), FactoredEvidence.fit(train, transport))
                utilities[transport] = estimated_utility(rows)
            decisions = [row for case in held_out for row in evaluate_case(case, models, utilities)]
            output.append({"size": body_size, "distance": distance, "workload": extra_work,
                           "fork_tick": FORK, "decision_deadline": DEADLINE, "optional_work_weight": OPTIONAL_WORK_WEIGHT,
                           "development_seeds": development, "held_out_seeds": seeds, "start_seed": start_seed,
                           "forecast": forecast_summary(held_out, models), "decisions": group_summary(decisions),
                           "checks": diagnostic_checks(held_out, decisions),
                           "max_energy_error": max(row["energy_error"] for row in decisions),
                           "trials": held_out, "decision_trials": decisions})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(SMALL, SIZE), default=SMALL)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--start-seed", type=int, default=220)
    parser.add_argument("--development", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--extra-work", type=float, default=0.64)
    args = parser.parse_args()
    if min(args.seeds, args.development, args.jobs) < 1 or args.start_seed < args.development:
        parser.error("use positive run counts and nonoverlapping development and held-out seeds")
    if not 0 <= args.extra_work < float("inf"):
        parser.error("extra work must be finite and nonnegative")
    print(json.dumps(run_study(args.size, args.seeds, args.start_seed, args.development,
                               args.jobs, args.extra_work), separators=(",", ":")))


if __name__ == "__main__":
    main()

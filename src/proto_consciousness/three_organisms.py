"""Compare two-organism sharing with a chain of three diagnostic organisms."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

import numpy as np

from .stage_d import CAUSES, LikelihoodTable, commit_label, learn_scripted, true_outcome
from .two_organisms import (
    ABSTAIN,
    CORRECT,
    WRONG,
    Observation,
    Organism,
    Packet,
    sample_incidents,
    score,
)


PAIR = ((0, 1),)
CHAIN = ((0, 1), (1, 2))
PAIR_BASELINE = "Two organisms, direct"
ISOLATED = "Three organisms, isolated"
ONE_HOP = "Three organisms, one hop"
TWO_HOPS = "Three organisms, two hops"
CUT = "Three organisms, cut link"
ECHO = "Three organisms, replayed reports"
EXTRA_PROBE = "Three organisms, one extra probe"


@dataclass
class RelayResult:
    organisms: list[Organism]
    reports_sent: int


def relay(
    local: tuple[tuple[Observation, ...], ...],
    tables: tuple[LikelihoodTable, ...],
    links: tuple[tuple[int, int], ...],
    rounds: int,
    *,
    replay: bool = False,
) -> RelayResult:
    """Send reports one hop per round. Forwarded reports retain their origin."""
    organisms = [
        Organism(readings[0].incident, table)
        for readings, table in zip(local, tables, strict=True)
    ]
    known = [list(readings) for readings in local]
    new = known
    ingress: list[dict[tuple[int, int, str], int]] = [{} for _ in organisms]
    for organism, readings in zip(organisms, local, strict=True):
        for reading in readings:
            organism.observe(reading)

    reports_sent = 0
    for tick in range(1, rounds + 1):
        outgoing = known if replay else new
        arrivals: list[list[tuple[int, Observation]]] = [[] for _ in organisms]
        for left, right in links:
            for sender, receiver in ((left, right), (right, left)):
                arrivals[receiver].extend(
                    (sender, reading)
                    for reading in outgoing[sender]
                    if replay or ingress[sender].get(reading.identity) != receiver
                )

        new = [[] for _ in organisms]
        for index, (organism, inbox) in enumerate(zip(organisms, arrivals, strict=True)):
            reports_sent += len(inbox)
            previous = organism.seen.copy()
            organism.receive(Packet(tuple(reading for _, reading in inbox), tick), tick)
            accepted = organism.seen - previous
            for sender, reading in inbox:
                if reading.identity in accepted:
                    accepted.remove(reading.identity)
                    ingress[index][reading.identity] = sender
                    new[index].append(reading)
            known[index].extend(new[index])
    return RelayResult(organisms, reports_sent)


@dataclass
class Condition:
    outcomes: np.ndarray
    reports_sent: int = 0


def compare(cases_per_cause: int, seed: int) -> dict[str, Condition]:
    if cases_per_cause < 1:
        raise ValueError("cases_per_cause must be positive")
    rng = np.random.default_rng(seed)
    causes, original = sample_incidents(cases_per_cause, rng)
    tables = tuple(learn_scripted() for _ in range(3))

    conditions = {
        name: Condition(np.empty((len(causes), participants), dtype=int))
        for name, participants in (
            (PAIR_BASELINE, 2),
            (ISOLATED, 3),
            (ONE_HOP, 3),
            (TWO_HOPS, 3),
            (CUT, 3),
            (ECHO, 3),
            (EXTRA_PROBE, 3),
        )
    }
    for incident, (cause, pair) in enumerate(zip(causes, original, strict=True)):
        # Move the link test from B to C while keeping its outcome identical.
        (link_reading,) = (reading for reading in pair[1] if reading.probe == "link_ping")
        local = (
            pair[0],
            tuple(reading for reading in pair[1] if reading.probe != "link_ping"),
            (replace(link_reading, origin=2),),
        )
        # The extra external report is a fresh observation under the same
        # simulator model. Rebroadcasting B's original report cannot add evidence.
        extra = Observation(incident, 2, "external", true_outcome("external", cause, rng))
        local_plus_extra = (local[0], local[1], (*local[2], extra))
        results = {
            PAIR_BASELINE: relay(pair, tables[:2], PAIR, 1),
            ISOLATED: relay(local, tables, (), 0),
            ONE_HOP: relay(local, tables, CHAIN, 1),
            TWO_HOPS: relay(local, tables, CHAIN, 2),
            CUT: relay(local, tables, PAIR, 2),
            ECHO: relay(local, tables, CHAIN, 2, replay=True),
            EXTRA_PROBE: relay(local_plus_extra, tables, CHAIN, 2),
        }
        for name, result in results.items():
            condition = conditions[name]
            condition.reports_sent += result.reports_sent
            condition.outcomes[incident] = [
                score(commit_label(organism.posterior, CAUSES), cause)
                for organism in result.organisms
            ]
    return conditions


def run(cases_per_cause: int, seed: int) -> None:
    conditions = compare(cases_per_cause, seed)
    incidents = len(CAUSES) * cases_per_cause
    print(f"{incidents:,} shared incidents, seed {seed}")
    print(f"{'Condition':<35} {'Correct':>8} {'Wrong':>8} {'Abstain':>8} {'Reports/case':>13}")
    for name, condition in conditions.items():
        correct, wrong, abstain = (
            np.mean(condition.outcomes == code) for code in (CORRECT, WRONG, ABSTAIN)
        )
        print(
            f"{name:<35} {correct:8.2%} {wrong:8.2%} {abstain:8.2%} "
            f"{condition.reports_sent / incidents:13.2f}"
        )
    print("\nCorrect by position in the three-organism chain")
    for name in (ISOLATED, ONE_HOP, TWO_HOPS, CUT, EXTRA_PROBE):
        a, b, c = np.mean(conditions[name].outcomes == CORRECT, axis=0)
        print(f"{name:<35} A {a:8.2%}  B {b:8.2%}  C {c:8.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-per-cause", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if args.cases_per_cause < 1:
        parser.error("--cases-per-cause must be positive")
    run(args.cases_per_cause, args.seed)

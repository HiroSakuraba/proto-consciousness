"""Run a matched test of evidence sharing between two diagnostic organisms.

Run with ``python -m proto_consciousness.two_organisms`` after installation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np

from proto_consciousness.stage_d import (
    CAUSES,
    LikelihoodTable,
    bayes,
    commit_label,
    learn_scripted,
    true_outcome,
)


PROBE_SETS = (("reference", "actuator"), ("external", "link_ping"))
FINAL_PROBE_TICK = 1
RELAY_DELAY = 1
DECISION_TICK = FINAL_PROBE_TICK + RELAY_DELAY
PACKET_ARRIVAL_TICK = FINAL_PROBE_TICK + RELAY_DELAY
LATE_ARRIVAL_TICK = PACKET_ARRIVAL_TICK + 1
NO_SHARING = "No sharing"
ON_TIME = "Same incident, on time"
LATE = "Same incident, after deadline"
CHECKED = "Unrelated incident, checked ID"
UNCHECKED = "Unrelated incident, unchecked ID"
CONDITIONS = (NO_SHARING, ON_TIME, LATE, CHECKED, UNCHECKED)
CORRECT, WRONG, ABSTAIN = range(3)


@dataclass(frozen=True)
class Observation:
    incident: int
    origin: int
    probe: str
    outcome: str

    @property
    def identity(self) -> tuple[int, int, str]:
        # Each organism runs each of its probes once per incident.
        return self.incident, self.origin, self.probe


@dataclass(frozen=True)
class Packet:
    observations: tuple[Observation, ...]
    arrival_tick: int


@dataclass
class Organism:
    incident: int
    table: LikelihoodTable
    posterior: np.ndarray = field(
        default_factory=lambda: np.full(len(CAUSES), 1.0 / len(CAUSES))
    )
    seen: set[tuple[int, int, str]] = field(default_factory=set)

    def observe(self, reading: Observation, *, check_incident: bool = True) -> None:
        if check_incident and reading.incident != self.incident:
            return
        if reading.identity in self.seen:
            return
        self.posterior = bayes(
            self.posterior, reading.probe, reading.outcome, self.table, CAUSES
        )
        self.seen.add(reading.identity)

    def receive(self, packet: Packet, tick: int, *, check_incident: bool = True) -> None:
        if packet.arrival_tick <= tick:
            for reading in packet.observations:
                self.observe(reading, check_incident=check_incident)


def sample_incidents(
    cases_per_cause: int, rng: np.random.Generator
) -> tuple[list[str], list[tuple[tuple[Observation, ...], ...]]]:
    causes = list(CAUSES) * cases_per_cause
    rng.shuffle(causes)
    sightings = []
    for incident, cause in enumerate(causes):
        readings = tuple(
            tuple(
                Observation(incident, origin, probe, true_outcome(probe, cause, rng))
                for probe in probes
            )
            for origin, probes in enumerate(PROBE_SETS)
        )
        sightings.append(readings)
    return causes, sightings


def diagnose(
    local: tuple[Observation, ...],
    table: LikelihoodTable,
    packet: Packet | None = None,
    *,
    check_incident: bool = True,
) -> str | None:
    organism = Organism(local[0].incident, table)
    for reading in local:
        organism.observe(reading)
    if packet is not None:
        organism.receive(packet, DECISION_TICK, check_incident=check_incident)
    return commit_label(organism.posterior, CAUSES)


def score(label: str | None, cause: str) -> int:
    if label == cause:
        return CORRECT
    if label is None:
        return ABSTAIN
    return WRONG


def compare(cases_per_cause: int, seed: int) -> tuple[list[str], dict[str, np.ndarray]]:
    """Replay the same observations in each message condition."""
    if cases_per_cause < 1:
        raise ValueError("cases_per_cause must be positive")
    rng = np.random.default_rng(seed)
    causes, sightings = sample_incidents(cases_per_cause, rng)
    # Re-pair entire reports, preserving their marginal probe and outcome
    # distributions. No recipient is paired with its original partner.
    order = rng.permutation(len(causes))
    wrong_incidents = np.empty_like(order)
    wrong_incidents[order] = np.roll(order, 1)

    tables = tuple(learn_scripted() for _ in PROBE_SETS)
    outcomes = {
        condition: np.empty((len(causes), len(PROBE_SETS)), dtype=int)
        for condition in CONDITIONS
    }
    for incident, cause in enumerate(causes):
        for side, table in enumerate(tables):
            local = sightings[incident][side]
            peer = sightings[incident][1 - side]
            unrelated_peer = sightings[wrong_incidents[incident]][1 - side]
            on_time = Packet(peer, PACKET_ARRIVAL_TICK)
            late = Packet(peer, LATE_ARRIVAL_TICK)
            wrong = Packet(unrelated_peer, PACKET_ARRIVAL_TICK)
            labels = (
                diagnose(local, table),
                diagnose(local, table, on_time),
                diagnose(local, table, late),
                diagnose(local, table, wrong),
                diagnose(local, table, wrong, check_incident=False),
            )
            for condition, label in zip(CONDITIONS, labels, strict=True):
                outcomes[condition][incident, side] = score(label, cause)

    return causes, outcomes


def run(cases_per_cause: int, seed: int) -> None:
    causes, outcomes = compare(cases_per_cause, seed)
    decisions = len(causes) * len(PROBE_SETS)
    print(f"{len(causes):,} incidents, {decisions:,} decisions per condition, seed {seed}")
    print(f"{'Condition':<36} {'Correct':>9} {'Wrong':>9} {'Abstain':>9} {'Both right':>11}")
    for condition, results in outcomes.items():
        correct, wrong, abstain = [
            np.mean(results == code) for code in (CORRECT, WRONG, ABSTAIN)
        ]
        both_right = np.mean(np.all(results == CORRECT, axis=1))
        print(f"{condition:<36} {correct:9.2%} {wrong:9.2%} {abstain:9.2%} {both_right:11.2%}")

    print("\nCorrect, without sharing → on-time sharing")
    print(f"{'Cause':<20} {'Organism A':>22} {'Organism B':>22}")
    alone = outcomes[NO_SHARING] == CORRECT
    together = outcomes[ON_TIME] == CORRECT
    for cause in CAUSES:
        mask = np.array(causes) == cause
        before = np.mean(alone[mask], axis=0)
        after = np.mean(together[mask], axis=0)
        change_a = f"{before[0]:8.2%} → {after[0]:8.2%}"
        change_b = f"{before[1]:8.2%} → {after[1]:8.2%}"
        print(f"{cause:<20} {change_a:>22} {change_b:>22}")

    recovered = np.mean(~alone & together)
    lost = np.mean(alone & ~together)
    print(f"On-time evidence rescued {recovered:.2%} of decisions.")
    print(f"It displaced an initially correct diagnosis in {lost:.2%} of all decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-per-cause", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if args.cases_per_cause < 1:
        parser.error("--cases-per-cause must be positive")
    run(args.cases_per_cause, args.seed)

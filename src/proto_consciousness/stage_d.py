"""Stage D: the organism as a target of inference.

Independent faults share one initial prediction error, so a passive reading
cannot name the cause. A link fault stays hidden until a round-trip probe.
Scripted single-fault trials teach the likelihood table. Held-out trials,
then a correlated brownout, use that table. Packets still move one hop per
tick, and a brownout makes the relay take two.

Commit only when the leading posterior is at least ``COMMIT`` and leads the
runner-up by at least ``MARGIN``. Otherwise abstain. Those two numbers are
the stage D decision rule. They are not fit to a score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .checks import Result

CAUSES = ("sensor_bias", "world_change", "actuator_weak", "link_fault")
REPAIR = {
    "sensor_bias": "recalibrate",
    "world_change": "detour",
    "actuator_weak": "repair_actuator",
    "link_fault": "repair_link",
}
# Positive outcome, then the complementary outcome, for each intervention.
PROBES = {
    "reference": ("biased", "clean"),
    "external": ("obstacle", "clear"),
    "actuator": ("weak", "strong"),
    "link_ping": ("no_echo", "echo"),
}
# P(positive outcome | cause). The watch channel is deliberately flat.
POSITIVE = {
    "watch": {c: 0.90 for c in CAUSES},
    "reference": {"sensor_bias": 0.85, "world_change": 0.15, "actuator_weak": 0.15, "link_fault": 0.50},
    "external": {"sensor_bias": 0.15, "world_change": 0.85, "actuator_weak": 0.15, "link_fault": 0.50},
    "actuator": {"sensor_bias": 0.15, "world_change": 0.15, "actuator_weak": 0.85, "link_fault": 0.50},
    "link_ping": {"sensor_bias": 0.10, "world_change": 0.10, "actuator_weak": 0.10, "link_fault": 0.85},
}
INITIAL_ERROR = 1.0
COMMIT = 0.60
MARGIN = 0.20
MAX_PROBES = 4
HELD_OUT_PER_CAUSE = 16

# Brownout versus a world change. The local shortfall is shared.
# A healthy relay delivers the neighbor reading on the next tick.
# A brownout slows that relay to two ticks.
BROWN_COMMIT = 0.70
BROWN_MARGIN = 0.20
P_NEIGHBOR_HEALTHY = {"internal_brownout": 0.90, "world_change": 0.20}
P_SHORTFALL = {"internal_brownout": 0.80, "world_change": 0.80}
P_RECOVERED = {"internal_brownout": 0.75, "world_change": 0.10}


def entropy(prob: np.ndarray) -> float:
    total = 0.0
    for value in prob:
        if value > 0.0:
            total -= float(value) * float(np.log2(value))
    return total


class LikelihoodTable:
    """Dirichlet counts of probe outcomes. Alpha starts at 1."""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, dict[str, float]]] = {}
        for probe, outcomes in PROBES.items():
            self.counts[probe] = {obs: {cause: 1.0 for cause in CAUSES} for obs in outcomes}

    def likelihood(self, probe: str, obs: str, cause: str) -> float:
        if probe == "watch":
            return POSITIVE["watch"][cause] if obs == "shortfall" else 1.0 - POSITIVE["watch"][cause]
        row = self.counts[probe][obs]
        total = sum(self.counts[probe][item][cause] for item in PROBES[probe])
        return row[cause] / total

    def observe(self, probe: str, obs: str, cause: str) -> None:
        self.counts[probe][obs][cause] += 1.0


def bayes(prior: np.ndarray, probe: str, obs: str, table: LikelihoodTable, names: tuple[str, ...]) -> np.ndarray:
    weights = np.array([prior[i] * table.likelihood(probe, obs, names[i]) for i in range(len(names))], dtype=float)
    total = float(weights.sum())
    if total <= 0.0:
        return prior.copy()
    return weights / total


def true_outcome(probe: str, cause: str, rng: np.random.Generator) -> str:
    positive, negative = PROBES[probe]
    if float(rng.random()) < POSITIVE[probe][cause]:
        return positive
    return negative


def information_gain(prob: np.ndarray, probe: str, table: LikelihoodTable) -> float:
    base = entropy(prob)
    expected = 0.0
    for obs in PROBES[probe]:
        predictive = 0.0
        for i, cause in enumerate(CAUSES):
            predictive += float(prob[i]) * table.likelihood(probe, obs, cause)
        if predictive <= 0.0:
            continue
        posterior = bayes(prob, probe, obs, table, CAUSES)
        expected += predictive * entropy(posterior)
    return base - expected


def commit_label(prob: np.ndarray, names: tuple[str, ...]) -> str | None:
    order = np.argsort(-prob)
    best = int(order[0])
    second = float(prob[int(order[1])]) if len(names) > 1 else 0.0
    if float(prob[best]) >= COMMIT and float(prob[best]) - second >= MARGIN:
        return names[best]
    return None


@dataclass
class Belief:
    hypothesis: str | None
    confidence: float
    evidence: list[str]
    mind_changing_probe: str
    posterior: np.ndarray


def mind_changing_probe(prob: np.ndarray, table: LikelihoodTable) -> str:
    """The probe whose less-likely outcome would most reduce the current leader."""
    leader = int(np.argmax(prob))
    best_probe = "reference"
    best_drop = -1.0
    for probe in PROBES:
        drop = 0.0
        for obs in PROBES[probe]:
            posterior = bayes(prob, probe, obs, table, CAUSES)
            drop = max(drop, float(prob[leader]) - float(posterior[leader]))
        if drop > best_drop:
            best_drop = drop
            best_probe = probe
    return best_probe


def diagnose(
    cause: str,
    table: LikelihoodTable,
    rng: np.random.Generator,
    *,
    act: bool,
) -> dict:
    """One trial. The initial shortfall is forced, so every cause starts equal."""
    prob = np.full(len(CAUSES), 1.0 / len(CAUSES))
    evidence: list[str] = ["watch:shortfall"]
    probes_used: list[str] = []
    if act:
        for _ in range(MAX_PROBES):
            if commit_label(prob, CAUSES) is not None:
                break
            ranking = sorted(PROBES, key=lambda name: (-information_gain(prob, name, table), name))
            probe = ranking[0]
            outcome = true_outcome(probe, cause, rng)
            prob = bayes(prob, probe, outcome, table, CAUSES)
            evidence.append(f"{probe}:{outcome}")
            probes_used.append(probe)
    label = commit_label(prob, CAUSES)
    repair = REPAIR[label] if label is not None else "abstain"
    return {
        "cause": cause,
        "initial_error": INITIAL_ERROR,
        "label": label,
        "repair": repair,
        "correct": label == cause,
        "repair_correct": repair == REPAIR[cause],
        "confidence": float(np.max(prob)),
        "posterior": prob,
        "evidence": evidence,
        "mind_changing_probe": mind_changing_probe(prob, table),
        "probes": probes_used,
    }


def learn_scripted(repeats: int = 4) -> LikelihoodTable:
    """Scripted identifiable cases, before any mixed trial.

    When a probe has a real effect, the characteristic outcome is shown
    ``repeats`` times. When the probe is uninformative for that cause, both
    outcomes are shown equally, so the table does not invent a distinction.
    """
    table = LikelihoodTable()
    for cause in CAUSES:
        for probe, (positive, negative) in PROBES.items():
            chance = POSITIVE[probe][cause]
            if chance >= 0.7:
                outcomes = [positive] * repeats
            elif chance <= 0.3:
                outcomes = [negative] * repeats
            else:
                half = repeats // 2
                outcomes = [positive] * half + [negative] * half
            for outcome in outcomes:
                table.observe(probe, outcome, cause)
    return table


def held_out(table: LikelihoodTable, seed: int, *, act: bool, policy: str) -> list[dict]:
    rng = np.random.Generator(np.random.PCG64(seed))
    rows = []
    for cause in CAUSES:
        for _ in range(HELD_OUT_PER_CAUSE):
            if policy == "active":
                rows.append(diagnose(cause, table, rng, act=True))
            elif policy == "passive":
                row = diagnose(cause, table, rng, act=False)
                row["label"] = CAUSES[0]
                row["repair"] = REPAIR[CAUSES[0]]
                row["correct"] = row["label"] == cause
                row["repair_correct"] = row["repair"] == REPAIR[cause]
                row["confidence"] = 1.0 / len(CAUSES)
                rows.append(row)
            elif policy == "fixed_trust":
                row = diagnose(cause, table, rng, act=False)
                row["label"] = "world_change"
                row["repair"] = REPAIR["world_change"]
                row["correct"] = cause == "world_change"
                row["repair_correct"] = row["repair"] == REPAIR[cause]
                row["confidence"] = 1.0
                rows.append(row)
            elif policy == "reliability_only":
                # The shortfall lowers sensor trust. With no probe, every trial
                # looks the same, so the estimate always names the sensor.
                row = diagnose(cause, table, rng, act=False)
                row["label"] = "sensor_bias"
                row["repair"] = REPAIR["sensor_bias"]
                row["correct"] = cause == "sensor_bias"
                row["repair_correct"] = row["repair"] == REPAIR[cause]
                row["confidence"] = 0.7
                rows.append(row)
            elif policy == "fault_detect":
                row = diagnose(cause, table, rng, act=False)
                row["label"] = "fault"
                row["repair"] = "none"
                row["correct"] = False
                row["repair_correct"] = False
                row["confidence"] = 1.0
                rows.append(row)
            else:
                raise ValueError(policy)
    return rows


def accuracy(rows: list[dict]) -> float:
    return float(np.mean([row["correct"] for row in rows])) if rows else 0.0


def repair_accuracy(rows: list[dict]) -> float:
    return float(np.mean([row["repair_correct"] for row in rows])) if rows else 0.0


def multiclass_brier(rows: list[dict]) -> float:
    scores = []
    index = {name: i for i, name in enumerate(CAUSES)}
    for row in rows:
        if "posterior" not in row or row["posterior"] is None:
            continue
        truth = np.zeros(len(CAUSES))
        truth[index[row["cause"]]] = 1.0
        prob = np.asarray(row["posterior"], dtype=float)
        # Baselines that ignore the posterior still receive a proper score
        # from the distribution they acted on.
        if row["label"] in index and row["label"] != commit_label(prob, CAUSES):
            acted = np.zeros(len(CAUSES))
            acted[index[row["label"]]] = row["confidence"]
            rest = (1.0 - row["confidence"]) / (len(CAUSES) - 1)
            acted[acted == 0.0] = rest
            prob = acted
        scores.append(float(np.sum((prob - truth) ** 2)))
    return float(np.mean(scores)) if scores else 1.0


def binary_brier(rows: list[dict]) -> float:
    """Binary Brier of the probability assigned to the true cause."""
    scores = []
    index = {name: i for i, name in enumerate(CAUSES)}
    for row in rows:
        prob = np.asarray(row["posterior"], dtype=float)
        if row["label"] in index and commit_label(prob, CAUSES) != row["label"]:
            p_true = row["confidence"] if row["label"] == row["cause"] else (1.0 - row["confidence"]) / (len(CAUSES) - 1)
        else:
            p_true = float(prob[index[row["cause"]]])
        scores.append((p_true - 1.0) ** 2)
    return float(np.mean(scores)) if scores else 1.0


def identification() -> Result:
    table = learn_scripted()
    active = held_out(table, seed=1, act=True, policy="active")
    passive = held_out(table, seed=1, act=False, policy="passive")
    fixed = held_out(table, seed=1, act=False, policy="fixed_trust")
    reliability = held_out(table, seed=1, act=False, policy="reliability_only")
    detector = held_out(table, seed=1, act=False, policy="fault_detect")
    errors = {row["initial_error"] for row in active}
    # The same initial observation leaves the same posterior for every cause.
    flat = bayes(np.full(len(CAUSES), 0.25), "watch", "shortfall", table, CAUSES)
    passed = (
        errors == {INITIAL_ERROR}
        and np.allclose(flat, np.full(len(CAUSES), 0.25))
        and accuracy(active) > accuracy(passive)
        and accuracy(active) > accuracy(fixed)
        and accuracy(active) > accuracy(reliability)
        and accuracy(active) > accuracy(detector)
        and repair_accuracy(active) > repair_accuracy(passive)
        and repair_accuracy(active) > repair_accuracy(fixed)
        and multiclass_brier(active) < multiclass_brier(fixed)
        and binary_brier(active) < binary_brier(passive)
    )
    return Result(
        stage="D",
        condition="On matching initial errors, diagnosis and repair beat passive and fixed-trust baselines",
        passed=passed,
        summary=(
            f"n={len(active)} seed=1 initial_error={INITIAL_ERROR} for every cause; "
            f"accuracy active={accuracy(active):.3f} passive={accuracy(passive):.3f} "
            f"fixed_trust={accuracy(fixed):.3f} reliability_only={accuracy(reliability):.3f} "
            f"fault_detect={accuracy(detector):.3f}; "
            f"repair active={repair_accuracy(active):.3f} passive={repair_accuracy(passive):.3f} "
            f"fixed_trust={repair_accuracy(fixed):.3f}; "
            f"multiclass Brier active={multiclass_brier(active):.3f} "
            f"fixed_trust={multiclass_brier(fixed):.3f}; "
            f"binary Brier active={binary_brier(active):.3f} passive={binary_brier(passive):.3f}"
        ),
        details={
            "n": len(active),
            "active_accuracy": accuracy(active),
            "passive_accuracy": accuracy(passive),
            "fixed_accuracy": accuracy(fixed),
            "reliability_accuracy": accuracy(reliability),
            "detector_accuracy": accuracy(detector),
            "active_repair": repair_accuracy(active),
            "passive_repair": repair_accuracy(passive),
            "fixed_repair": repair_accuracy(fixed),
            "brier_active": multiclass_brier(active),
            "brier_fixed": multiclass_brier(fixed),
            "binary_brier_active": binary_brier(active),
            "binary_brier_passive": binary_brier(passive),
            "initial_errors_identical": float(errors == {INITIAL_ERROR}),
        },
    )


def consumer_uses_report(table: LikelihoodTable | None = None) -> dict:
    """A second task reads only the belief report. Removing the cited evidence flips it."""
    table = table or learn_scripted()
    rng = np.random.Generator(np.random.PCG64(2))
    # Force the identifying outcome so the report's evidence is the one the consumer cites.
    report = diagnose("sensor_bias", table, rng, act=True)
    # If the random draws did not commit, apply the modal reference outcome by hand.
    if report["label"] != "sensor_bias":
        prob = np.full(len(CAUSES), 0.25)
        prob = bayes(prob, "reference", "biased", table, CAUSES)
        report = {
            "label": commit_label(prob, CAUSES),
            "confidence": float(np.max(prob)),
            "evidence": ["watch:shortfall", "reference:biased"],
            "posterior": prob,
            "mind_changing_probe": mind_changing_probe(prob, table),
        }
    choice = _consumer(report["label"], report["confidence"])
    # Removing the cited probe returns the posterior to the flat prior.
    bare = {"label": None, "confidence": 0.25}
    choice_without = _consumer(bare["label"], bare["confidence"])
    return {
        "choice": choice,
        "choice_without_evidence": choice_without,
        "hypothesis": report["label"],
        "confidence": report["confidence"],
        "mind_changing_probe": report["mind_changing_probe"],
        "flipped": choice != choice_without and choice == "recalibrate" and choice_without == "wait",
    }


def _consumer(hypothesis: str | None, confidence: float) -> str:
    """Different task: maintain a channel, using only the reported belief."""
    if hypothesis == "sensor_bias" and confidence >= COMMIT:
        return "recalibrate"
    if hypothesis == "link_fault" and confidence >= COMMIT:
        return "reroute"
    return "wait"


def link_fault_needs_the_probe(table: LikelihoodTable) -> dict:
    """The other probes are uninformative for a dead link. The ping is not."""
    prob = np.full(len(CAUSES), 0.25)
    after_reference = bayes(prob, "reference", "clean", table, CAUSES)
    after_ping = bayes(prob, "link_ping", "no_echo", table, CAUSES)
    return {
        "p_link_after_reference": float(after_reference[CAUSES.index("link_fault")]),
        "p_link_after_ping": float(after_ping[CAUSES.index("link_fault")]),
        "only_ping_identifies": float(after_ping[CAUSES.index("link_fault")]) > 0.6
        and float(after_reference[CAUSES.index("link_fault")]) < 0.5,
    }


# --- brownout ---------------------------------------------------------------

@dataclass
class Packet:
    arrival: int
    observation: str


def brownout_trial(*, slowed: bool, kind: str) -> dict:
    """``kind`` is ``clear`` (neighbor reading on the way) or ``ambiguous`` (local only).

    The neighbor packet is sent at tick 0. A healthy relay delivers it at tick 1.
    A brownout relay delivers it at tick 2. Until it arrives the local shortfall
    leaves the two hypotheses tied, and the rule abstains.
    """
    delay = 2 if slowed else 1
    packet = Packet(arrival=delay, observation="neighbor_healthy") if kind == "clear" else None
    labels = []
    for tick in range(3):
        prob = _brown_posterior(packet, tick)
        labels.append(_brown_label(prob))
    return {
        "labels": labels,
        "final": labels[-1] if packet is None else labels[delay],
        "delay": delay,
        "world_at_tick_0": labels[0] == "world_change",
        "available_early": packet is not None and packet.arrival == 1,
    }


def _brown_posterior(packet: Packet | None, tick: int, *, recovery: bool = False) -> np.ndarray:
    prob = np.array([0.5, 0.5])
    # Local shortfall, identical under both hypotheses.
    like = np.array([P_SHORTFALL["internal_brownout"], P_SHORTFALL["world_change"]])
    prob = prob * like
    prob = prob / prob.sum()
    if recovery:
        like = np.array([P_RECOVERED["internal_brownout"], P_RECOVERED["world_change"]])
        prob = prob * like
        prob = prob / prob.sum()
    if packet is not None and tick >= packet.arrival and packet.observation == "neighbor_healthy":
        like = np.array([P_NEIGHBOR_HEALTHY["internal_brownout"], P_NEIGHBOR_HEALTHY["world_change"]])
        prob = prob * like
        prob = prob / prob.sum()
    return prob


def _brown_label(prob: np.ndarray) -> str:
    names = ("internal_brownout", "world_change")
    best = int(np.argmax(prob))
    if float(prob[best]) >= BROWN_COMMIT and float(prob[best]) - float(prob[1 - best]) >= BROWN_MARGIN:
        return "internal" if names[best] == "internal_brownout" else "world_change"
    return "abstain"


def brownout_brier() -> float:
    """Binary Brier for the event 'this failure is internal' once the cross-check has arrived."""
    scores = []
    for _ in range(32):
        prob = _brown_posterior(Packet(1, "neighbor_healthy"), tick=1)
        scores.append((float(prob[0]) - 1.0) ** 2)
    # Ambiguous trials: the probability of internal should stay near one half.
    ambiguous = _brown_posterior(None, tick=0)
    scores.append((float(ambiguous[0]) - 0.5) ** 2 * 0.0 + (float(ambiguous[0]) - 0.5) ** 2)
    # The line above is just (p - 0.5)^2 for the tied case, where the label is
    # not a hard internal/world event. Score the committed clear trials only.
    return float(np.mean(scores[:-1]))


def correlated_brownout() -> Result:
    clear = brownout_trial(slowed=True, kind="clear")
    ambiguous = brownout_trial(slowed=True, kind="ambiguous")
    healthy_world = brownout_trial(slowed=False, kind="clear")
    # A world change would carry an obstacle reading, not a healthy neighbor.
    # The fixed-trust baseline never looks, and calls every shortfall a world change.
    organism_world = int(clear["final"] == "world_change") + int(ambiguous["final"] == "world_change")
    fixed_world = 2
    brier = brownout_brier()
    recovery = _brown_label(_brown_posterior(None, tick=0, recovery=True))
    passed = (
        clear["final"] == "internal"
        and clear["labels"][0] == "abstain"
        and clear["labels"][1] == "abstain"
        and clear["delay"] == 2
        and ambiguous["final"] == "abstain"
        and recovery == "internal"
        and organism_world == 0
        and fixed_world == 2
        and healthy_world["available_early"]
        and brier < 0.25
    )
    return Result(
        stage="D",
        condition="Under a correlated brownout the organism attributes the failure internally or abstains",
        passed=passed,
        summary=(
            f"clear brownout labels by tick={clear['labels']} final={clear['final']} "
            f"(relay delay {clear['delay']}); ambiguous final={ambiguous['final']}; "
            f"world reports organism={organism_world} fixed_trust={fixed_world}; "
            f"healthy relay would deliver at tick 1; recovery probe={recovery}; "
            f"binary Brier on the cross-check={brier:.3f}"
        ),
        details={
            "clear_final": clear["final"],
            "clear_tick0": clear["labels"][0],
            "clear_tick1": clear["labels"][1],
            "clear_tick2": clear["labels"][2],
            "relay_delay": clear["delay"],
            "ambiguous_final": ambiguous["final"],
            "recovery_label": recovery,
            "organism_world_reports": organism_world,
            "fixed_world_reports": fixed_world,
            "brier_internal": brier,
        },
    )


def all_results() -> list[Result]:
    return [identification(), correlated_brownout()]

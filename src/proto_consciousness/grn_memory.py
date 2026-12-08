"""Fixed-weight 3-node dynamical GRN memory per cell (Levin's 'Where is the Memory?').

Each cell carries a tiny 3-variable continuous dynamical motif ``x = (x0, x1, x2)``
with completely fixed topology and weights (zero synaptic plasticity and no
explicit ``deque[Note]`` scratchpad):

- ``x0`` (cue trace): excited by a neutral cue, decays with a short time constant.
- ``x1`` (bistable memory latch): sigmoid bistable switch with two stable
  attractors (``x1* ~ 0.02`` naive and ``x1* ~ 0.98`` conditioned) separated by
  an unstable saddle at ``0.50``. Coincidence ``x0 * stress`` drives ``x1``
  across the saddle into the upper attractor; unreinforced ``x0 * (1 - stress)``
  drives it back to the lower attractor (extinction / reversal).
- ``x2`` (slow effector): tracks ``x1`` and gates anticipatory preparation when
  ``x0`` is subsequently poked.

This lets us run Levin's perturbative readout assay directly on ``SheetTissue``:
after paired vs. shuffled training and a quiet washout with yoked reserves
(``match_storage``), structural parameters and reserves are 100% identical, yet
poking the tissue with a neutral cue elicits anticipatory preparation only in
the paired attractor—and reverses under extinction.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from statistics import mean

import numpy as np

from .conditioning_study import CHALLENGE_WORK, LEAD, RADIUS, SPAN, WINDOW, match_storage, storage_gap
from .front_study import (
    ANNOUNCED_LOAD,
    EXERCISE_LOAD,
    STRESS_TICKS,
    WIDTH,
    Front,
    SheetNetwork,
    SheetTissue,
    affected_sites,
    sheet_links,
)
from .tissue import NODE_ALARM, PREPARE_COST, PREPARED_INFLOW, REGION_SIZE, Metabolism, Physiology
from .vesicles import IntakeRule, VesicleChannel

# Fixed GRN motif parameters (never mutated during training or testing).
TRAINING_PAIRS = 8
TRAINING_GAPS = (0, 1, 2)

CUE_DECAY = 0.88
CUE_INPUT = 0.95
BISTABLE_SLOPE = 8.0
BISTABLE_SADDLE = 0.50
LATCH_PAIR_GAIN = 6.5
LATCH_EXTINCT_GAIN = 14.0
LATCH_DT = 0.30
EFFECTOR_RATE = 0.25
REINFORCEMENT_DECAY = 0.985
REINFORCEMENT_RATE = 0.32
REINFORCEMENT_GAIN = 2.5
PREPARE_GATE_X2 = 0.60
PREPARE_GATE_X0 = 0.35


@dataclass
class GRNMemoryTissue(SheetTissue):
    """SheetTissue with a fixed-weight GRN and optional slow reinforcement state."""

    grn_enabled: bool = True
    reinforcement_trace: bool = False
    grn: np.ndarray = field(init=False)
    grn_preparations: int = field(default=0, init=False)
    preparation_until: dict[int, int] = field(default_factory=dict, init=False)
    _cue_pulse: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        n = self.network.size
        # Start in the naive low-attractor resting state (~0.02).
        self.grn = np.full((n, 4 if self.reinforcement_trace else 3), 0.02, dtype=float)
        self.grn[:, 0] = 0.0
        self.grn[:, 3:] = 0.0
        self._cue_pulse = np.zeros(n, dtype=float)

    def inject_cue(self, node: int, strength: float = CUE_INPUT) -> None:
        """Deliver a neutral cue pulse to a cell's sensory node x0."""
        self._cue_pulse[node] = max(self._cue_pulse[node], strength)

    def _step_grn(self) -> None:
        if not self.grn_enabled:
            self._cue_pulse.fill(0.0)
            return
        n = self.network.size
        stress = np.zeros(n, dtype=float)
        if self.stressed:
            stress[list(self.stressed)] = 1.0
            for node in self.stressed:
                for nbr in self.baseline_contacts[node]:
                    stress[nbr] = max(stress[nbr], 0.70)

        x0 = self.grn[:, 0]
        x1 = self.grn[:, 1]
        x2 = self.grn[:, 2]

        # x0: fast cue trace.
        next_x0 = np.clip(CUE_DECAY * x0 + self._cue_pulse, 0.0, 1.0)
        self._cue_pulse.fill(0.0)

        # x1: true bistable sigmoid toggle switch (attractors at ~0.02 and ~0.98).
        # Coincidence (x0 * stress) pushes across saddle to upper attractor.
        # Late unreinforced cue (x0 in (0.15, 0.45) with stress == 0) extinguishes.
        extinct_window = (next_x0 > 0.15) & (next_x0 < 0.45)
        coincidence = next_x0 * stress
        reinforcement = LATCH_PAIR_GAIN * coincidence
        if self.reinforcement_trace:
            x3 = self.grn[:, 3]
            next_x3 = REINFORCEMENT_DECAY * x3 + REINFORCEMENT_RATE * coincidence * (1.0 - x3)
            reinforcement += REINFORCEMENT_GAIN * next_x3 * coincidence
            self.grn[:, 3] = next_x3
        logit = (
            BISTABLE_SLOPE * (x1 - BISTABLE_SADDLE)
            + reinforcement
            - LATCH_EXTINCT_GAIN * np.where(extinct_window, next_x0 * (1.0 - stress), 0.0)
        )
        target_x1 = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
        next_x1 = np.clip(x1 + LATCH_DT * (target_x1 - x1), 0.0, 1.0)

        # x2: slow effector tracking the bistable latch.
        next_x2 = np.clip(x2 + EFFECTOR_RATE * (next_x1 - x2), 0.0, 1.0)

        self.grn[:, 0] = next_x0
        self.grn[:, 1] = next_x1
        self.grn[:, 2] = next_x2

    def replace_nodes(self, nodes: tuple[int, ...]) -> None:
        super().replace_nodes(nodes)
        for node in nodes:
            self.grn[node, :3] = (0.0, 0.02, 0.02)
            self.grn[node, 3:] = 0.0
            self._cue_pulse[node] = 0.0
            self.preparation_until.pop(node, None)

    def advance(self, *, conserving: bool = False) -> None:
        for node, expiry in tuple(self.preparation_until.items()):
            if self.tick >= expiry:
                self.prepared.discard(node)
                del self.preparation_until[node]
        self._step_grn()
        for token, (offer, _) in tuple(self.channel.received.items()):
            if offer.recipient == self.site and offer.signal == ("conditioning", "cue"):
                del self.channel.received[token]
                self.inject_cue(self.site)
                for nbr in self.baseline_contacts[self.site]:
                    self.inject_cue(nbr, CUE_INPUT * 0.75)

        if self.grn_enabled:
            # Anticipatory preparation fires purely from fixed-rule readout:
            # x0 (active cue) AND x2 (upper attractor basin).
            for node in range(self.network.size):
                if (
                    node != self.network.failed
                    and node not in self.prepared
                    and node not in self.stressed
                    and self.grn[node, 0] >= PREPARE_GATE_X0
                    and self.grn[node, 2] >= PREPARE_GATE_X2
                ):
                    if self.prepare(node, ANNOUNCED_LOAD, LEAD):
                        self.preparation_until[node] = self.tick + LEAD + STRESS_TICKS
                        self.grn_preparations += 1

        super().advance(conserving=conserving)

    def passive_hardware_signature(self) -> tuple[float, ...]:
        """Return fixed structural weights—identical before and after training."""
        return (
            CUE_DECAY,
            CUE_INPUT,
            BISTABLE_SLOPE,
            BISTABLE_SADDLE,
            LATCH_PAIR_GAIN,
            LATCH_EXTINCT_GAIN,
            LATCH_DT,
            EFFECTOR_RATE,
            *((REINFORCEMENT_DECAY, REINFORCEMENT_RATE, REINFORCEMENT_GAIN) if self.reinforcement_trace else ()),
        )


def _run_grn_window(
    body: GRNMemoryTissue, *, cue: bool, shortage: bool, work: float = EXERCISE_LOAD
) -> dict:
    lead_tick = body.tick + LEAD
    front = Front(body.site, body.witness, RADIUS, SPAN, lead_tick, 0, shortage)
    schedule = affected_sites(body.network.size, front) if shortage else {}
    preps_before = body.grn_preparations
    if cue:
        body.channel.release(body, body.witness, body.site, ("conditioning", "cue"), 0.0)
    below_floor = set()
    prepared_before_onset = 0
    for _ in range(WINDOW):
        prev_stress = body.stressed
        now = body.tick + 1
        body.stressed = {
            node for node, onset in schedule.items() if onset <= now < onset + STRESS_TICKS
        }
        body.prepared.difference_update(prev_stress - body.stressed)
        for node in sorted(body.stressed):
            body.apply_load(node, work)
            if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                if body.pay_at(node, PREPARE_COST):
                    body.prepared.add(node)
        body.advance()
        if body.tick < lead_tick:
            prepared_before_onset = max(prepared_before_onset, len(body.prepared))
        below_floor.update(
            node for node in body.stressed if body.node_reserves[node] < NODE_ALARM
        )
    return {
        "prepared_before_onset": prepared_before_onset,
        "grn_preparations": body.grn_preparations - preps_before,
        "exposed_below_floor": len(below_floor),
        "site_latch_x1": float(body.grn[body.site, 1]),
        "site_effector_x2": float(body.grn[body.site, 2]),
        "energy_error": body.energy_error,
    }


def training_events(gap_windows: int, *, unpaired_first: bool = False) -> tuple[tuple[bool, bool, bool], ...]:
    """Return (cue, paired shortage, unpaired shortage) for each window."""
    if gap_windows < 0:
        raise ValueError("Training gaps must be nonnegative")
    # Match cue times exactly. Counterbalance whether unpaired loads happen
    # before or after the cue block, with an empty window between blocks.
    spaced = tuple(range(0, TRAINING_PAIRS * (1 + gap_windows), 1 + gap_windows))
    second = tuple(spaced[-1] + 2 + slot for slot in spaced)
    cue_slots, unpaired_slots = (second, spaced) if unpaired_first else (spaced, second)
    return tuple((slot in cue_slots, slot in cue_slots, slot in unpaired_slots)
                 for slot in range(second[-1] + 1))


def _settle_training(body: GRNMemoryTissue, ticks: int) -> None:
    for _ in range(ticks):
        body.advance()


def _standardize_probe_reserve(body: GRNMemoryTissue) -> None:
    # A controlled reserve draw gives the normal preparation policy a reason
    # to act even after the long training schedule has replenished reserves.
    debit = max(0.0, body.node_reserves[body.site] - (NODE_ALARM + 0.65))
    body.pay_at(body.site, debit)


def _grn_probe(body: GRNMemoryTissue) -> dict:
    body.inject_cue(body.site)
    return _run_grn_window(body, cue=False, shortage=False, work=CHALLENGE_WORK)


def run_grn_memory_assay(
    size: int = 512, seeds: int = 4, washout_ticks: int = 36, *, reinforcement_trace: bool = False,
) -> dict:
    """Compare matched cue and shortage counts at several training cadences."""
    if seeds < 1 or washout_ticks < 0:
        raise ValueError("Use positive seeds and a nonnegative washout")
    cases = {}
    for gap in TRAINING_GAPS:
        rows = []
        for seed in range(seeds):
            events = training_events(gap, unpaired_first=seed % 2 == 1)
            site = size // 2 + WIDTH + 8 + (seed % 12)
            metabolism = Metabolism()
            ticks = WINDOW * (len(events) + 8) + 2 * washout_ticks
            stock = 32 * (ticks * (2.3 / REGION_SIZE + PREPARED_INFLOW) + metabolism.fuel_per_cell)
            paired = GRNMemoryTissue(
                SheetNetwork(size, sheet_links(size)), 1, False, source=stock,
                physiology=Physiology(metabolism=metabolism), site=site,
                witness=site - SPAN * WIDTH, channel=VesicleChannel(seed + 101), intake=IntakeRule(),
                reinforcement_trace=reinforcement_trace,
            )
            unpaired = deepcopy(paired)
            single_pair = None
            for cue, paired_shortage, unpaired_shortage in events:
                if cue:
                    paired.inject_cue(site)
                    unpaired.inject_cue(site)
                _run_grn_window(paired, cue=False, shortage=paired_shortage)
                _run_grn_window(unpaired, cue=False, shortage=unpaired_shortage)
                if paired_shortage and single_pair is None:
                    single_pair = deepcopy(paired)

            assert single_pair is not None
            for body in (paired, unpaired, single_pair):
                _settle_training(body, washout_ticks)
            match_storage(paired, unpaired)
            reserve_gap = storage_gap(paired, unpaired)["max_cell_reserve_gap"]

            # Replace the receiving cell's latch and effector with the unpaired
            # state and leave its other state and reserves intact.
            cleared = deepcopy(paired)
            cleared.grn[site, 1:3] = unpaired.grn[site, 1:3]
            quiet = deepcopy(paired)
            extinguished = deepcopy(paired)
            for _ in range(6):
                _grn_probe(extinguished)
            _settle_training(extinguished, washout_ticks)
            latch = {name: float(body.grn[site, 1]) for name, body in (
                ("paired", paired), ("unpaired", unpaired), ("extinguished", extinguished), ("single_pair", single_pair),
            )}
            fixed = paired.passive_hardware_signature() == unpaired.passive_hardware_signature()
            natural = _grn_probe(deepcopy(paired))
            for body in (paired, unpaired, cleared, quiet, extinguished, single_pair):
                _standardize_probe_reserve(body)
            results = {
                "paired": _grn_probe(paired),
                "paired_natural_reserve": natural,
                "unpaired": _grn_probe(unpaired),
                "latch_cleared": _grn_probe(cleared),
                "no_probe": _run_grn_window(quiet, cue=False, shortage=False),
                "extinguished": _grn_probe(extinguished),
                "single_pair": _grn_probe(single_pair),
            }
            rows.append({"seed": seed, "hardware_weights_identical": fixed, "reserve_gap": reserve_gap,
                         "pre_probe_latch": latch, "outcomes": results})
        cases[str(gap)] = {
            "training_windows": len(events),
            "cue_count_per_arm": sum(cue for cue, _, _ in events),
            "shortage_count_per_arm": sum(shortage for _, shortage, _ in events),
            "probe_preparation_rates": {
                name: mean(row["outcomes"][name]["prepared_before_onset"] > 0 for row in rows)
                for name in rows[0]["outcomes"]
            },
            "hardware_weights_identical": all(row["hardware_weights_identical"] for row in rows),
            "max_yoked_reserve_gap": max(row["reserve_gap"] for row in rows),
            "max_energy_error": max(result["energy_error"] for row in rows for result in row["outcomes"].values()),
            "rows": rows,
        }
    return {
        "size": size, "seeds": seeds, "washout_ticks": washout_ticks,
        "reinforcement_trace": reinforcement_trace, "by_gap_windows": cases,
    }

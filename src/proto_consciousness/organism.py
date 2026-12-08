"""Combine fixed-weight GRN memory, local oscillators, and a workspace.

The study varies the imposed slow oscillator drive, workspace entry, and
extinction updating independently. The suppression arms are model interventions.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, field
import json
from statistics import mean

import numpy as np

from .conditioning_study import CHALLENGE_WORK, LEAD, RADIUS, SPAN, WINDOW
from .emergent_waves import COUPLING_K, WaveTissue
from .front_study import (
    ANNOUNCED_LOAD,
    INFLOW_FRACTION,
    EXERCISE_LOAD,
    STRESS_TICKS,
    WIDTH,
    Front,
    SheetNetwork,
    affected_sites,
    sheet_links,
)
from .grn_memory import (
    BISTABLE_SADDLE,
    BISTABLE_SLOPE,
    CUE_DECAY,
    CUE_INPUT,
    EFFECTOR_RATE,
    LATCH_DT,
    LATCH_EXTINCT_GAIN,
    LATCH_PAIR_GAIN,
    PREPARE_GATE_X0,
    PREPARE_GATE_X2,
)
from .inner_screen import InnerScreenWorkspace, PatchProposal
from .contract import W_MESSAGE
from .tissue import NODE_ALARM, PREPARE_COST, PREPARED_INFLOW, REGION_SIZE, Metabolism, Physiology
from .valence_field import DEFAULT_STRESS_COUPLING
from .vesicles import IntakeRule, VesicleChannel


@dataclass
class OrganismTissue(WaveTissue):
    """Unified organism combining ValenceTissue, WaveTissue, fixed-weight GRN, and InnerScreen."""

    grn_enabled: bool = True
    workspace_enabled: bool = True
    workspace_gain: float = 1.0
    extinction_scale: float = 1.0
    grn: np.ndarray = field(init=False)
    workspace: InnerScreenWorkspace = field(default_factory=InnerScreenWorkspace, init=False)
    preparation_until: dict[int, int] = field(default_factory=dict, init=False)
    grn_proposals: int = field(default=0, init=False)
    _cue_pulse: np.ndarray = field(init=False, repr=False)
    _broadcast_for_cue: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 <= self.workspace_gain <= 1.0 or not 0.0 <= self.extinction_scale <= 1.0:
            raise ValueError("Workspace and extinction gains must lie in [0, 1]")
        n = self.network.size
        self.grn = np.full((n, 3), 0.02, dtype=float)
        self.grn[:, 0] = 0.0
        self._cue_pulse = np.zeros(n, dtype=float)

    def inject_cue(self, node: int, strength: float = CUE_INPUT) -> None:
        """Deliver a neutral cue pulse to a cell's sensory node x0."""
        self._cue_pulse[node] = max(self._cue_pulse[node], strength)
        if node == self.site:
            self._broadcast_for_cue = False

    def set_anesthesia(self, strength: float) -> None:
        """Set the strength of the imposed slow oscillator drive."""
        if not 0.0 <= strength <= 1.0:
            raise ValueError("anesthesia strength must lie in [0.0, 1.0]")
        self.anesthesia_strength = strength

    def passive_hardware_signature(self) -> tuple[float, ...]:
        """Fixed GRN parameters—identical across naive, conditioned, and reversed states."""
        return (
            CUE_DECAY,
            CUE_INPUT,
            BISTABLE_SLOPE,
            BISTABLE_SADDLE,
            LATCH_PAIR_GAIN,
            LATCH_EXTINCT_GAIN,
            LATCH_DT,
            EFFECTOR_RATE,
        )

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

        next_x0 = np.clip(CUE_DECAY * x0 + self._cue_pulse, 0.0, 1.0)
        self._cue_pulse.fill(0.0)

        extinct_window = (next_x0 > 0.15) & (next_x0 < 0.45)
        logit = (
            BISTABLE_SLOPE * (x1 - BISTABLE_SADDLE)
            + LATCH_PAIR_GAIN * (next_x0 * stress)
            - (LATCH_EXTINCT_GAIN * self.extinction_scale)
            * np.where(extinct_window, next_x0 * (1.0 - stress), 0.0)
        )
        target_x1 = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
        next_x1 = np.clip(x1 + LATCH_DT * (target_x1 - x1), 0.0, 1.0)
        next_x2 = np.clip(x2 + EFFECTOR_RATE * (next_x1 - x2), 0.0, 1.0)

        self.grn[:, 0] = next_x0
        self.grn[:, 1] = next_x1
        self.grn[:, 2] = next_x2

    def _propose_to_inner_screen(self) -> None:
        if not (self.grn_enabled and self.workspace_enabled) or self._broadcast_for_cue:
            return
        node = self.site
        if (
            node == self.network.failed
            or node in self.prepared
            or node in self.stressed
            or self.grn[node, 0] < PREPARE_GATE_X0
            or self.grn[node, 2] < PREPARE_GATE_X2
        ):
            return
        self.grn_proposals += 1
        wave_gate = self.workspace_gain * float(self.slow_gate_open()[node])
        proposal = PatchProposal(
            patch_id=self.patch_of(node),
            origin=node,
            kind="shortage",
            urgency=max(0.75, float(self.grn[node, 2])),
            precision=float(self.g[node, W_MESSAGE]),  # W_MESSAGE precision from modulation
            wave_gate=wave_gate,
            neighbor_healthy=False,
            load=STRESS_TICKS * (CHALLENGE_WORK + (1.0 - INFLOW_FRACTION) * 2.3 / 16),
            due=self.tick + LEAD,
        )
        broadcasts = self.workspace.contest([proposal], tick=self.tick)
        if broadcasts:
            self._broadcast_for_cue = True
            actions = self.workspace.apply_covert_action(self, broadcasts[0])
            if actions.get("metabolic_preparation"):
                self.preparation_until[node] = self.tick + LEAD + STRESS_TICKS

    def replace_nodes(self, nodes: tuple[int, ...]) -> None:
        super().replace_nodes(nodes)
        for node in nodes:
            self.grn[node] = (0.0, 0.02, 0.02)
            self._cue_pulse[node] = 0.0
            self.preparation_until.pop(node, None)
            if node == self.site:
                self._broadcast_for_cue = False

    def advance(self, *, conserving: bool = False) -> None:
        for node, expiry in tuple(self.preparation_until.items()):
            if self.tick >= expiry:
                self.prepared.discard(node)
                del self.preparation_until[node]
        self._step_grn()
        before_prepared = set(self.prepared)
        super().advance(conserving=conserving)
        self._propose_to_inner_screen()
        for node in self.prepared - before_prepared:
            self.preparation_until.setdefault(node, self.tick + LEAD + STRESS_TICKS)


def _run_organism_window(
    body: OrganismTissue, *, cue: bool, shortage: bool, work: float = EXERCISE_LOAD
) -> dict:
    lead_tick = body.tick + LEAD
    front = Front(body.site, body.witness, RADIUS, SPAN, lead_tick, 0, shortage)
    schedule = affected_sites(body.network.size, front) if shortage else {}
    pre_probe_x1 = float(body.grn[body.site, 1])
    ignitions_before = body.workspace.ignitions
    props_before = body.wave_gated_propagations
    wave_preps_before = body.wave_preparations
    if cue:
        body.inject_cue(body.site)
    below_floor = set()
    prepared_before_onset = 0
    work_unserved = 0.0
    for _ in range(WINDOW):
        prev_stress = body.stressed
        now = body.tick + 1
        body.stressed = {
            node for node, onset in schedule.items() if onset <= now < onset + STRESS_TICKS
        }
        body.prepared.difference_update(prev_stress - body.stressed)
        for node in sorted(body.stressed):
            work_unserved += body.apply_load(node, work)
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
        "ignited": body.workspace.ignitions > ignitions_before,
        "prepared_before_onset": prepared_before_onset,
        "wave_gated_propagations": body.wave_gated_propagations - props_before,
        "wave_preparations": body.wave_preparations - wave_preps_before,
        "work_unserved": work_unserved,
        "exposed_below_floor": len(below_floor),
        "exposed_total": len(schedule) if shortage else 0,
        "distressed_fraction": len(below_floor) / len(schedule) if shortage else 0.0,
        "pre_probe_grn_x1": pre_probe_x1,
        "site_grn_x1": float(body.grn[body.site, 1]),
        "site_grn_x2": float(body.grn[body.site, 2]),
        "mean_kuramoto_coherence": mean(body.order_parameter_history[-WINDOW:]),
        "energy_error": body.energy_error,
    }


def run_reversal_under_anesthesia_study(
    size: int = 512, seeds: int = 4, washout_ticks: int = 36
) -> dict:
    """Separate oscillator, workspace, and extinction effects on recall."""
    if seeds < 1 or washout_ticks < 0:
        raise ValueError("Use positive seeds and a nonnegative washout")
    recall_conditions = {
        "awake_recall": (0.0, 1.0, True),
        "slow_drive_recall": (0.85, 1.0, True),
        "workspace_suppressed_recall": (0.0, 0.0, True),
        "silent_recall": (0.0, 1.0, False),
    }
    extinction_conditions = {
        "awake_extinction": (0.0, 1.0),
        "slow_drive_extinction": (0.85, 1.0),
        "suppressed_extinction_update": (0.0, 0.0),
    }
    arm_names = (*recall_conditions, *extinction_conditions)
    per_arm: dict[str, list[dict]] = {name: [] for name in arm_names}
    hardware_identical = True

    for seed in range(seeds):
        site = size // 2 + WIDTH * 3 + 10 + (seed % 8)
        witness = site - SPAN * WIDTH
        metabolism = Metabolism()
        stock = 32 * (900 * (2.3 / REGION_SIZE + PREPARED_INFLOW) + metabolism.fuel_per_cell)
        base = OrganismTissue(
            SheetNetwork(size, sheet_links(size)),
            1,
            False,
            source=stock,
            physiology=Physiology(metabolism=metabolism),
            site=site,
            witness=witness,
            channel=VesicleChannel(seed + 501),
            intake=IntakeRule(),
            stress_coupling=DEFAULT_STRESS_COUPLING,
            wave_seed=seed + 71,
            coupling_k=COUPLING_K,
            anesthesia_strength=0.0,
        )
        sig_before = base.passive_hardware_signature()

        # Phase 1: Awake Pavlovian pairing (8 windows) + washout.
        for _ in range(8):
            _run_organism_window(base, cue=True, shortage=True)
        for _ in range(washout_ticks):
            base.advance()
        hardware_identical = hardware_identical and (
            base.passive_hardware_signature() == sig_before
        )

        # Start each recall probe from a clone of the same trained snapshot.
        for name, (drive, workspace_gain, cue) in recall_conditions.items():
            trial = deepcopy(base)
            trial.set_anesthesia(drive)
            trial.workspace_gain = workspace_gain
            for _ in range(12):
                trial.advance()
            per_arm[name].append(
                _run_organism_window(trial, cue=cue, shortage=True, work=CHALLENGE_WORK)
            )

        # Match the settling and unreinforced cue exposures, then restore the
        # same parameters in all arms before probing for retained memory.
        for name, (drive, extinction_scale) in extinction_conditions.items():
            trial = deepcopy(base)
            trial.set_anesthesia(drive)
            trial.extinction_scale = extinction_scale
            for _ in range(12):
                trial.advance()
            for _ in range(6):
                _run_organism_window(trial, cue=True, shortage=False)
            trial.set_anesthesia(0.0)
            trial.extinction_scale = 1.0
            for _ in range(washout_ticks):
                trial.advance()
            per_arm[name].append(
                _run_organism_window(trial, cue=True, shortage=False, work=CHALLENGE_WORK)
            )

    summary = {}
    for name, rows in per_arm.items():
        summary[name] = {
            "ignition_rate": mean(r["ignited"] for r in rows),
            "mean_prepared_before_onset": mean(r["prepared_before_onset"] for r in rows),
            "mean_wave_gated_propagations": mean(r["wave_gated_propagations"] for r in rows),
            "mean_work_unserved": mean(r["work_unserved"] for r in rows),
            "mean_distressed_fraction": (
                mean(r["distressed_fraction"] for r in rows) if rows[0]["exposed_total"] else None
            ),
            "mean_pre_probe_grn_x1": mean(r["pre_probe_grn_x1"] for r in rows),
            "mean_site_grn_x1": mean(r["site_grn_x1"] for r in rows),
            "mean_kuramoto_coherence": mean(r["mean_kuramoto_coherence"] for r in rows),
            "max_energy_error": max(r["energy_error"] for r in rows),
        }
    return {
        "size": size,
        "seeds": seeds,
        "washout_ticks": washout_ticks,
        "hardware_weights_identical": hardware_identical,
        "settling_ticks": 12,
        "arms": summary,
        "runs": per_arm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_reversal_under_anesthesia_study(size=args.size, seeds=args.seeds), indent=2))


if __name__ == "__main__":
    main()

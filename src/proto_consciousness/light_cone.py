"""Operational Cognitive Light Cone (Stage G) and integrated benchmark study.

Implements ``CognitiveLightCone(LightCone)`` by sweeping
``(spatial_separation, temporal_horizon)`` across the tissue and comparing an
active configuration (stress sharing + emergent waves + inner-screen ignition)
against a boundary-clamped isolated baseline. A bin ``(separation, horizon)``
counts as inside the organism's operational cognitive light cone when collective
viability (fraction of exposed cells kept above ``NODE_ALARM``) exceeds the
clamped control by at least ``VIABILITY_GATE`` (frozen a priori).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from statistics import mean

from .emergent_waves import COUPLING_K, MIN_FORWARD_PHASE, FastBurst, WaveTissue, run_emergent_wave_study
from .front_study import (
    ANNOUNCED_LOAD,
    EXERCISE_LOAD,
    STRESS_TICKS,
    WIDTH,
    Front,
    SheetNetwork,
    affected_sites,
    sheet_links,
)
from .grn_memory import run_grn_memory_assay
from .future import LightCone
from .inner_screen import FlexibleAccessSuite, InnerScreenWorkspace, PatchProposal
from .tissue import NODE_ALARM, PREPARE_COST, Metabolism, Physiology
from .valence_field import DEFAULT_STRESS_COUPLING, run_stress_sharing_comparison
from .vesicles import DemandNotice, IntakeRule, VesicleChannel

VIABILITY_GATE = 0.38  # Frozen gate: >=38pp viability gain over clamped isolated control.
DEFAULT_SEPARATIONS = (2, 4, 6)
DEFAULT_HORIZONS = (6, 10, 14)


@dataclass(frozen=True)
class ArmConfig:
    stress_coupling: float
    coupling_k: float
    anesthesia_strength: float
    use_workspace: bool
    raise_gift_targets: bool = True
    forecast_preparation: bool = True
    guard_gift_transfers: bool = True
    min_forward_phase: float | None = None


ARMS: dict[str, ArmConfig] = {
    "clamped_isolated": ArmConfig(0.0, 0.0, 0.0, False),
    "stress_sharing": ArmConfig(DEFAULT_STRESS_COUPLING, 0.0, 0.0, False),
    "emergent_waves": ArmConfig(DEFAULT_STRESS_COUPLING, COUPLING_K, 0.0, False),
    "slow_drive_control": ArmConfig(DEFAULT_STRESS_COUPLING, COUPLING_K, 0.85, True),
    "full_inner_screen": ArmConfig(DEFAULT_STRESS_COUPLING, COUPLING_K, 0.0, True),
}


def _evaluate_bin(
    body_size: int, separation: int, horizon: int, cfg: ArmConfig, seed: int
) -> dict:
    if body_size not in (512, 1024) or not 1 <= separation <= body_size // (2 * WIDTH) or horizon < 1:
        raise ValueError("Use a supported sheet size, cross-boundary separation, and positive horizon")
    center = body_size // 2 + 12
    witness = center - separation * WIDTH
    front = Front(center, witness, radius=3, span=separation, lead=horizon, seed=seed, occurs=True)
    body = WaveTissue(
        SheetNetwork(body_size, sheet_links(body_size)),
        1,
        False,
        physiology=Physiology(metabolism=Metabolism()),
        site=center,
        witness=witness,
        channel=VesicleChannel(seed + 11),
        intake=IntakeRule(),
        stress_coupling=cfg.stress_coupling,
        valence_modulation=cfg.stress_coupling > 0.0 or cfg.use_workspace,
        wave_seed=seed + 31,
        coupling_k=cfg.coupling_k,
        anesthesia_strength=cfg.anesthesia_strength,
        raise_gift_targets=cfg.raise_gift_targets,
        forecast_preparation=cfg.forecast_preparation,
        guard_gift_transfers=cfg.guard_gift_transfers,
        min_forward_phase=cfg.min_forward_phase,
    )
    ws = InnerScreenWorkspace() if cfg.use_workspace else None
    sites = affected_sites(body_size, front)
    end = max(sites.values()) + STRESS_TICKS
    distressed = set()
    ignited = False

    token = body.channel.release(
        body, witness, center, ("warning", "inlet_and_work"), 0.0, notice=DemandNotice(ANNOUNCED_LOAD, horizon),
    )
    notice = None
    arrival = None
    work_unserved = 0.0
    for tick in range(1, end + 1):
        body.stressed = {
            node for node, onset in sites.items() if onset <= tick < onset + STRESS_TICKS
        }
        for node in tuple(body.prepared):
            if node in sites and tick >= sites[node] + STRESS_TICKS:
                body.prepared.discard(node)
        for node in sorted(body.stressed):
            work_unserved += body.apply_load(node, EXERCISE_LOAD)
            if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                if body.pay_at(node, PREPARE_COST):
                    body.prepared.add(node)

        body.advance()

        delivery = body.channel.received.pop(token, None)
        if delivery is not None:
            arrival = tick
            notice = delivery[0].notice
        if notice is not None and tick < notice.due:
            if ws is not None and body.slow_gate_open()[center]:
                proposal = PatchProposal(
                    patch_id=body.patch_of(center), origin=center, kind="shortage",
                    urgency=0.80, precision=0.85, wave_gate=1.0, neighbor_healthy=False,
                    load=notice.energy, due=notice.due,
                )
                broadcasts = ws.contest([proposal], tick=tick)
                if broadcasts:
                    ignited = True
                    ws.apply_covert_action(body, broadcasts[0])
                    notice = None
            elif ws is None and cfg.coupling_k > 0.0:
                body.inject_burst(center, FastBurst("shortage", center, notice.energy, notice.due, ttl=6))
                notice = None

        distressed.update(
            node for node in body.stressed if body.node_reserves[node] < NODE_ALARM
        )

    viability = 1.0 - len(distressed) / len(sites)
    return {
        "viability": viability,
        "distressed_fraction": len(distressed) / len(sites),
        "ignited": ignited,
        "warning_sent": token is not None,
        "warning_arrival_tick": arrival,
        "warning_energy": body.channel.release_energy + body.channel.unpack_energy,
        "work_unserved": work_unserved,
        "valence_preparations": body.valence_preparations,
        "wave_hops": body.wave_gated_propagations,
        "wave_preparations": body.wave_preparations,
        "energy_error": body.energy_error,
    }


class CognitiveLightCone(LightCone):
    """Operational cognitive-light-cone scorer over (separation, horizon) bins."""

    def __init__(self, arm: str = "full_inner_screen", seeds: int = 3) -> None:
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        self.arm = arm
        if seeds < 1:
            raise ValueError("Use at least one seed")
        self.seeds = seeds

    def score(self, body_size: int, separation: int, horizon: int) -> dict:
        active_cfg = ARMS[self.arm]
        clamped_cfg = ARMS["clamped_isolated"]
        active_runs = [
            _evaluate_bin(body_size, separation, horizon, active_cfg, seed)
            for seed in range(self.seeds)
        ]
        clamped_runs = [
            _evaluate_bin(body_size, separation, horizon, clamped_cfg, seed)
            for seed in range(self.seeds)
        ]
        active_v = mean(r["viability"] for r in active_runs)
        clamped_v = mean(r["viability"] for r in clamped_runs)
        gain = active_v - clamped_v
        in_cone = gain >= VIABILITY_GATE
        if in_cone and (separation, horizon) not in self.bins:
            self.bins.append((separation, horizon))
        return {
            "arm": self.arm,
            "body_size": body_size,
            "separation": separation,
            "horizon": horizon,
            "active_viability": active_v,
            "clamped_viability": clamped_v,
            "viability_gain": gain,
            "in_light_cone": in_cone,
            "ignition_rate": mean(r["ignited"] for r in active_runs),
            "warning_sent_rate": mean(r["warning_sent"] for r in active_runs),
            "warning_opened_rate": mean(r["warning_arrival_tick"] is not None for r in active_runs),
            "mean_warning_energy": mean(r["warning_energy"] for r in active_runs),
            "mean_work_unserved": mean(r["work_unserved"] for r in active_runs),
            "runs": active_runs,
            "control_runs": clamped_runs,
            "max_energy_error": max(
                max(r["energy_error"] for r in active_runs),
                max(r["energy_error"] for r in clamped_runs),
            ),
        }

    def sweep(
        self,
        body_size: int = 512,
        separations: tuple[int, ...] = DEFAULT_SEPARATIONS,
        horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    ) -> dict:
        cells = [
            self.score(body_size, sep, hor)
            for sep in separations
            for hor in horizons
        ]
        area = sum(c["in_light_cone"] for c in cells) / len(cells)
        return {
            "arm": self.arm,
            "body_size": body_size,
            "light_cone_area": area,
            "mean_viability_gain": mean(c["viability_gain"] for c in cells),
            "max_energy_error": max(c["max_energy_error"] for c in cells),
            "bins": cells,
        }


def run_integrated_study(size: int = 512, seeds: int = 3) -> dict:
    """Run all five unified mechanism studies and return a JSON-serializable report."""
    light_cones = {
        arm: CognitiveLightCone(arm=arm, seeds=seeds).sweep(body_size=size)
        for arm in ("stress_sharing", "emergent_waves", "slow_drive_control", "full_inner_screen")
    }
    return {
        "size": size,
        "seeds": seeds,
        "valence_stress_sharing": run_stress_sharing_comparison(size=size, seeds=seeds),
        "grn_dynamical_memory": run_grn_memory_assay(size=size, seeds=seeds),
        "emergent_waves_and_anesthesia": run_emergent_wave_study(size=size, seeds=seeds),
        "inner_screen_access_suite": FlexibleAccessSuite().run("all"),
        "cognitive_light_cones": light_cones,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run_integrated_study(size=args.size, seeds=args.seeds), indent=2))


if __name__ == "__main__":
    main()

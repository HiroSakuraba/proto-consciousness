"""Rerun diagnosis and test anticipation through a locally powered body interface."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import json
from random import Random
from statistics import mean

import numpy as np

from .adaptive_relay import Network, distance, seed_ring
from .adaptive_study import randomized_links
from .embodied_study import (
    SIZE, Body, Incident, acquire, evaluation_cases, matrices, region, run_trial,
)
from .tissue import NODE_ALARM, PREPARE_COST, Metabolism, Physiology, Tissue
from .vesicles import DemandNotice, IntakeRule, VesicleChannel, VesicleRule, VesicleTissue

# Approximate observation model for the optional paid orientation action.
STEER_MODEL = np.array([[[0.94, 0.05, 0.05], [0.06, 0.95, 0.95]]])
SHOCK = 4.60
DISTANCES = (4, 8, 12)
LEADS = (4, 8, 12)


@dataclass(frozen=True)
class DiagnosisArm:
    physiology: Physiology | None
    layout: str = "learned"
    clamp_trend: bool = False
    packets: bool = False
    payload_energy: float = 0.0
    remote_enabled: bool = True
    intake: IntakeRule | None = None


ARMS = {
    "pooled_original": DiagnosisArm(None),
    "local_full": DiagnosisArm(Physiology()),
    "local_always_awake": DiagnosisArm(Physiology(sleep=False)),
    "local_no_sharing": DiagnosisArm(Physiology(share=False)),
    "local_fixed_view": DiagnosisArm(Physiology(steer=False)),
    "local_clamp_trend": DiagnosisArm(Physiology(), clamp_trend=True),
    "local_ring": DiagnosisArm(Physiology(), "ring"),
    "local_wire_matched_random": DiagnosisArm(Physiology(), "random"),
}

PACKET_ARMS = {
    "local_packet_option": DiagnosisArm(Physiology(), packets=True, payload_energy=0.9),
    "isolated_wires_only": DiagnosisArm(Physiology(), "isolated"),
    "isolated_local_probes": DiagnosisArm(Physiology(), "isolated", remote_enabled=False),
    "isolated_packet_message": DiagnosisArm(Physiology(), "isolated", packets=True),
    "isolated_packet_message_energy": DiagnosisArm(Physiology(), "isolated", packets=True, payload_energy=0.9),
}

METABOLISM = Metabolism()
METABOLIC_PHYSIOLOGY = Physiology(metabolism=METABOLISM)
METABOLIC_DIAGNOSTIC_ARMS = {
    "pooled_original": ARMS["pooled_original"],
    "local_full": ARMS["local_full"],
    "isolated_local_probes": PACKET_ARMS["isolated_local_probes"],
    "isolated_packet_message_energy": PACKET_ARMS["isolated_packet_message_energy"],
    "isolated_metabolic_local_probes": DiagnosisArm(METABOLIC_PHYSIOLOGY, "isolated", remote_enabled=False),
    "isolated_metabolic_legacy": DiagnosisArm(METABOLIC_PHYSIOLOGY, "isolated", packets=True, payload_energy=0.9),
    "isolated_metabolic_forecast": DiagnosisArm(METABOLIC_PHYSIOLOGY, "isolated", packets=True,
                                               payload_energy=0.9, intake=IntakeRule()),
}


def diagnostic_episode(incident: Incident, network: Network, model: np.ndarray, arm: DiagnosisArm) -> dict:
    body: Body | None = None
    if arm.physiology is not None:
        arguments = dict(site=incident.site, witness=incident.witness, physiology=arm.physiology)
        if arm.packets:
            body = VesicleTissue(network, region(incident.site, network.size), incident.declining, **arguments,
                                 channel=VesicleChannel(incident.seed), carried_energy=arm.payload_energy,
                                 intake=arm.intake)
        else:
            body = Tissue(network, region(incident.site, network.size), incident.declining, **arguments)
        if arm.physiology.steer:
            model = np.concatenate((model, STEER_MODEL))
    trial = run_trial(incident, network, model, clamp=arm.clamp_trend, body=body,
                      remote_enabled=arm.remote_enabled)
    metrics = asdict(trial)
    if isinstance(body, Tissue):
        metric_names = ("wake_count", "wake_energy", "upkeep_energy", "shared_energy",
                        "share_count", "site_distress", "node_low")
        metrics.update({name: getattr(body, name) for name in metric_names})
        metrics["patient_node_distress_ticks"] = body.node_distress[body.patient]
        metrics["donor_node_distress_ticks"] = body.node_distress[1 - body.patient]
        if body.physiology.metabolism is not None:
            metrics["energy_produced"] = body.energy_produced
            metrics["site_energy_produced"] = body.site_energy_produced
    if isinstance(body, VesicleTissue):
        metrics.update(body.channel.statistics())
        if body.intake is not None:
            metrics.update(body.intake_statistics())
    return metrics


def summarize_diagnosis(rows: list[dict]) -> dict:
    metadata = {"first_action", "interregion", "witness_distance", "energy_error"}
    result = {key: mean(row[key] for row in rows) for key in rows[0] if key not in metadata}
    distant = [row for row in rows if row["interregion"] and row["witness_distance"] >= 8]
    result["distant_remote_read"] = mean(row["remote_read"] for row in distant) if distant else None
    result["episodes"] = len(rows)
    result["distant_episodes"] = len(distant)
    result["max_energy_error"] = max(row["energy_error"] for row in rows)
    result["first_action_changes"] = sum(a["first_action"] != b["first_action"]
                                         for a, b in zip(rows[::2], rows[1::2], strict=True))
    return result


@dataclass(frozen=True)
class WarningCase:
    source: int
    site: int
    lead: int
    separation: int
    true_warning: bool
    replacements: tuple[int, ...]
    seed: int = 0


@dataclass(frozen=True)
class WarningResult:
    cue_received: bool
    cue_tick: int
    prepared_in_time: bool
    preparation_ticks: int
    prepared_site_reserve: float
    avoided_shortage: bool
    unserved_load: float
    donor_distress_ticks: int
    shared_energy: float
    wire_upkeep: float
    wake_energy: float
    packet_cost: int
    failure_seen: bool
    rerouted: bool
    crossing: tuple[tuple[int, int], ...]
    energy_error: float
    packet_metrics: dict | None = None
    site_production_before_load: float | None = None


@dataclass(frozen=True)
class WarningPackets:
    signal: bool = True
    energy: float = 0.0
    accept: bool = True
    intake: IntakeRule | None = None
    rule: VesicleRule = VesicleRule()
    starting_sender_reserve: float | None = None


PACKET_WARNING_ARMS = {
    "intact_packet_option": (False, WarningPackets(energy=0.9)),
    "isolated_no_packet": (True, None),
    "isolated_packet_message": (True, WarningPackets()),
    "isolated_packet_energy": (True, WarningPackets(signal=False, energy=0.9)),
    "isolated_packet_message_energy": (True, WarningPackets(energy=0.9)),
    "isolated_packet_rejected": (True, WarningPackets(energy=0.9, accept=False)),
}

FORECAST_PACKETS = WarningPackets(energy=0.9, intake=IntakeRule())
METABOLIC_WARNING_ARMS = {
    # None leaves existing physiology intact. A numeric rate switches just
    # the recipient's conversion rate; donors use the same default otherwise.
    "isolated_predictive_no_metabolism": (FORECAST_PACKETS, None),
    "isolated_metabolic_no_channel": (None, METABOLISM.rate),
    "isolated_metabolic_legacy": (WarningPackets(energy=0.9), METABOLISM.rate),
    "isolated_metabolic_reserve_only": (replace(FORECAST_PACKETS, intake=IntakeRule(forecast=False)), METABOLISM.rate),
    "isolated_metabolic_forecast": (FORECAST_PACKETS, METABOLISM.rate),
    "isolated_metabolic_slow": (FORECAST_PACKETS, 0.04),
    "isolated_metabolic_fast": (FORECAST_PACKETS, 0.28),
    "isolated_metabolic_energy_only": (replace(FORECAST_PACKETS, signal=False), METABOLISM.rate),
}


def warning_episode(
    case: WarningCase, network: Network, *, send_cue: bool, clamp_boundary: bool,
    turnover: bool, allow_preparation: bool = True, packets: WarningPackets | None = None,
    site_production_rate: float | None = None, trace_transport: bool = False,
) -> WarningResult:
    size = network.size
    patch = region(case.site, size)
    # Keep the local allocation fixed if the outside cue source changes.
    physiology = METABOLIC_PHYSIOLOGY if site_production_rate is not None else Physiology()
    arguments = dict(site=case.site, witness=(case.site + size // 2) % size,
                     turnover=case.replacements if turnover else (), physiology=physiology)
    if packets is not None and packets.starting_sender_reserve is not None:
        arguments["starting_donor"] = (case.source, packets.starting_sender_reserve)
    if packets is None:
        body = Tissue(network, patch, False, **arguments)
    else:
        body = VesicleTissue(network, patch, False, **arguments, channel=VesicleChannel(case.seed, packets.rule),
                             permit_intake=packets.accept, intake=packets.intake)
    if site_production_rate is not None:
        body.production_rate[case.site] = site_production_rate
    delivered = False
    if isinstance(body, VesicleTissue) and packets is not None and body.can_release_between(case.source, case.site):
        signal = ("watch", "shortfall") if send_cue and packets.signal else None
        notice = DemandNotice(SHOCK, case.lead) if signal is not None and packets.intake is not None else None
        token = body.channel.release(body, case.source, case.site, signal, packets.energy, notice=notice)
        if token is not None:
            received = body.await_offer(token, case.lead - 1)
            delivered = received is not None and received.signal is not None
    elif send_cue and (packets is None or packets.signal):
        def inside_links_only(left: int, right: int) -> bool:
            return region(left, size) == region(right, size)

        delivered = body.send(
            case.source, case.site, "watch", "shortfall", case.lead - 1, training=False,
            leg_limit=case.lead - 1, crossing=inside_links_only if clamp_boundary else None,
        )
    cue_tick = body.tick if delivered else -1
    prepared = (delivered and allow_preparation
                and body.prepare(case.site, SHOCK, case.lead - body.tick))
    while body.tick < case.lead:
        body.advance()

    energy_before_load = body.channel.delivered_energy if isinstance(body, VesicleTissue) else 0.0
    transport = {}
    if trace_transport and isinstance(body, VesicleTissue):
        transport = {
            "packets_encountered_before_load": body.channel.accepted + body.channel.rejected,
            "packets_expired_before_load": body.channel.expired,
            "packets_accepted_before_load": body.channel.accepted,
        }
    site_production = body.site_energy_produced if physiology.metabolism is not None else None
    before = body.node_reserves[case.site]
    unserved = body.apply_load(case.site, SHOCK) if case.true_warning else 0.0
    avoided = body.node_reserves[case.site] >= NODE_ALARM and unserved <= 1e-10
    body.prepared.clear()
    for _ in range(3):
        body.advance(conserving=not avoided)
    crossings = {
        (left, right) for delivery in body.deliveries for path in delivery.paths
        for left, right in zip(path, path[1:]) if region(left, size) != region(right, size)
    }
    packet_metrics = body.channel.statistics() if isinstance(body, VesicleTissue) else None
    if packet_metrics is not None:
        packet_metrics.update(transport)
        packet_metrics["packet_energy_before_load"] = energy_before_load
        if body.intake is not None:
            packet_metrics.update(body.intake_statistics())
    return WarningResult(
        delivered, cue_tick, prepared, case.lead - cue_tick if prepared else 0, before, avoided,
        unserved, body.node_distress[1 - patch], body.shared_energy, body.upkeep_energy,
        body.wake_energy, body.traffic_cost, any(d.interrupted for d in body.deliveries),
        any(d.repair_ticks for d in body.deliveries), tuple(sorted(crossings)), body.energy_error,
        packet_metrics, site_production,
    )


def warning_cases(
    seed: int, per_cell: int, gateway: int, *, size: int = SIZE,
    distances: tuple[int, ...] = DISTANCES, leads: tuple[int, ...] = LEADS,
) -> list[WarningCase]:
    rng = Random(seed + 21001)
    result = []
    half = size // 2
    for span in distances:
        matches = [
            (source, site) for source in range(half)
            for site in sorted({(source - span) % size, (source + span) % size})
            if site >= half and gateway not in (source, site)
        ]
        if not matches or not 1 <= span <= half:
            raise ValueError(f"No cross-region warning endpoints at distance {span} in {size} nodes")
        for lead in leads:
            for index in range(per_cell):
                source, site = rng.choice(matches)
                outside = [node for node in range(half) if node not in (source, gateway)]
                inside = [node for node in range(half, size) if node not in (site, gateway)]
                replacements = tuple(rng.sample(outside, 4) + rng.sample(inside, 4))
                packet_seed = (seed * 10000 + span * 100 + lead * 10 + index if size == SIZE
                               else seed * 100000000 + span * 100000 + lead * 1000 + index)
                result.append(WarningCase(source, site, lead, span, index % 4 != 0, replacements, packet_seed))
    return result


WARNING_ARMS = ("intact", "relay_cut", "turnover", "cue_no_preparation", "no_cue", "boundary_clamped")


def warning_summary(trials: list[tuple[WarningCase, WarningResult]]) -> dict:
    actual = [trial for case, trial in trials if case.true_warning]
    sham = [trial for case, trial in trials if not case.true_warning]
    cue_ticks = [trial.cue_tick for trial in actual if trial.cue_received]
    active_gateways = {link for _, trial in trials for link in trial.crossing}
    result = {
        "true_episodes": len(actual),
        "sham_episodes": len(sham),
        "received": mean(t.cue_received for t in actual) if actual else None,
        "mean_cue_tick_when_received": mean(cue_ticks) if cue_ticks else None,
        "prepared": mean(t.prepared_in_time for t in actual) if actual else None,
        "protected_at_shock": mean(t.avoided_shortage for t in actual) if actual else None,
        "mean_reserve_at_shock": mean(t.prepared_site_reserve for t in actual) if actual else None,
        "mean_unserved_load": mean(t.unserved_load for t in actual) if actual else None,
        "mean_communication_cost": mean(t.packet_cost for t in actual) if actual else None,
        "mean_sham_preparation_ticks": mean(t.preparation_ticks for t in sham) if sham else None,
        "mean_sham_preparation_setup_cost": mean(PREPARE_COST * t.prepared_in_time for t in sham) if sham else None,
        "mean_donor_node_distress_ticks": mean(t.donor_distress_ticks for t in actual) if actual else None,
        "mean_share_delivered": mean(t.shared_energy for t in actual) if actual else None,
        "mean_upkeep_energy": mean(t.wire_upkeep for t in actual) if actual else None,
        "mean_wake_energy": mean(t.wake_energy for t in actual) if actual else None,
        "failure_seen": mean(t.failure_seen for t in actual) if actual else None,
        "rerouted_after_failure": mean(t.rerouted for t in actual) if actual else None,
        "gateway_pairs": [list(route) for route in sorted(active_gateways)],
        "max_energy_error": max(t.energy_error for _, t in trials),
    }
    packet_metrics = [t.packet_metrics for t in actual if t.packet_metrics is not None]
    if packet_metrics:
        result.update({key: mean(row[key] for row in packet_metrics) for key in packet_metrics[0]})
        refused = [t for t in actual if t.packet_metrics and t.packet_metrics.get("refused_sufficient_supply")]
        if "refused_sufficient_supply" in result:
            result["sufficient_supply_refusals"] = len(refused)
            result["protected_given_sufficient_refusal"] = mean(t.avoided_shortage for t in refused) if refused else None
    production = [t.site_production_before_load for t in actual if t.site_production_before_load is not None]
    if production:
        result["site_production_before_load"] = mean(production)
    return result


def experiment(
    seeds: int, pairs: int, epochs: int, per_cell: int, *, vesicles: bool = False, metabolism: bool = False,
) -> dict:
    diagnostics = defaultdict(list)
    warnings = defaultdict(list)
    diagnostic_seeds = []
    warning_seeds = []
    if metabolism:
        diagnostic_arms = METABOLIC_DIAGNOSTIC_ARMS
        warning_arms = (*WARNING_ARMS, "isolated_no_packet", "isolated_packet_message_energy", *METABOLIC_WARNING_ARMS)
    else:
        diagnostic_arms = ARMS | PACKET_ARMS if vesicles else ARMS
        warning_arms = (*WARNING_ARMS, *PACKET_WARNING_ARMS) if vesicles else WARNING_ARMS
    mediation = {"clamped_pairs": 0, "clamped_reserve_difference_max": 0.0,
                 "clamped_preparation_changes": 0, "intact_pairs": 0,
                 "intact_reserve_changes": 0, "intact_protection_changes": 0}
    for seed in range(seeds):
        adaptation, calibration, gateway = acquire(seed, epochs)
        learned = adaptation.network.links
        layouts = {
            "learned": learned, "ring": seed_ring(SIZE),
            "random": randomized_links(SIZE, learned, seed + 4096),
        }
        isolated = {link for link in learned if region(link[0]) == region(link[1])}
        layouts["isolated"] = isolated
        model = matrices(calibration)
        shifted = evaluation_cases(seed, pairs, gateway, shifted=True)
        conditions = {
            "familiar_region": evaluation_cases(seed, pairs, gateway, shifted=False),
            "shifted_region": shifted,
            "shifted_with_relay_cut": [replace(incident, failed_relay=gateway) for incident in shifted],
        }
        diagnostic_block = {"seed": seed, "training_relay": gateway, "wire": adaptation.network.wire}
        for condition, incidents in conditions.items():
            diagnostic_block[condition] = {}
            for name, arm in diagnostic_arms.items():
                rows = [
                    diagnostic_episode(incident, Network(SIZE, layouts[arm.layout], failed=incident.failed_relay),
                                       model, arm)
                    for incident in incidents
                ]
                diagnostics[condition, name].extend(rows)
                diagnostic_block[condition][name] = summarize_diagnosis(rows)
        diagnostic_seeds.append(diagnostic_block)

        warning_block = {name: [] for name in warning_arms}
        for case in warning_cases(seed, per_cell, gateway):
            responses = {}
            for name in warning_arms:
                disconnect, packets = PACKET_WARNING_ARMS.get(name, (False, None))
                site_rate = None
                if name in METABOLIC_WARNING_ARMS:
                    packets, site_rate = METABOLIC_WARNING_ARMS[name]
                    disconnect = True
                network = Network(SIZE, isolated if disconnect else learned,
                                  failed=gateway if name == "relay_cut" else None)
                response = warning_episode(
                    case, network, send_cue=name not in ("no_cue", "isolated_no_packet", "isolated_metabolic_no_channel"),
                    clamp_boundary=name == "boundary_clamped",
                    turnover=name == "turnover", allow_preparation=name != "cue_no_preparation",
                    packets=packets, site_production_rate=site_rate,
                )
                responses[name] = response
                warnings[name].append((case, response))
                warning_block[name].append((case, response))
            base = responses["no_cue"]
            for treatment, label in (("boundary_clamped", "clamped"), ("intact", "intact")):
                other = responses[treatment]
                mediation[f"{label}_pairs"] += 1
                change = abs(other.prepared_site_reserve - base.prepared_site_reserve)
                if label == "clamped":
                    mediation["clamped_reserve_difference_max"] = max(mediation["clamped_reserve_difference_max"], change)
                    mediation["clamped_preparation_changes"] += other.prepared_in_time != base.prepared_in_time
                else:
                    mediation["intact_reserve_changes"] += change > 1e-7
                    if case.true_warning:
                        mediation["intact_protection_changes"] += other.avoided_shortage and not base.avoided_shortage
        warning_seeds.append({name: warning_summary(rows) for name, rows in warning_block.items()})

    by_condition = {
        condition: {arm: summarize_diagnosis(diagnostics[condition, arm]) for arm in diagnostic_arms}
        for condition in conditions
    }
    by_distance_horizon = {}
    for span in DISTANCES:
        for lead in LEADS:
            by_distance_horizon[f"distance_{span}_lead_{lead}"] = {
                name: warning_summary([(case, trial) for case, trial in rows
                                       if case.separation == span and case.lead == lead])
                for name, rows in warnings.items()
            }
    design = {"seeds": seeds, "pairs_per_seed": pairs, "training_epochs": epochs, "cue_cases_per_cell": per_cell}
    if vesicles or metabolism:
        design["vesicles"] = asdict(VesicleRule())
    if metabolism:
        design["metabolism"] = asdict(METABOLISM)
        design["intake"] = asdict(IntakeRule())
        design["recipient_rates"] = {name: rate for name, (_, rate) in METABOLIC_WARNING_ARMS.items() if rate is not None}
    return {
        "design": design,
        "diagnostics": by_condition, "diagnostic_seeds": diagnostic_seeds,
        "warning": {name: warning_summary(rows) for name, rows in warnings.items()},
        "warning_distance_and_lead": by_distance_horizon, "warning_seeds": warning_seeds,
        "boundary_mediation": mediation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--cue-cases", type=int, default=12)
    parser.add_argument("--vesicles", action="store_true", help="include optional medium packets and isolated controls")
    parser.add_argument("--metabolism", action="store_true", help="compare local production and forecast-based packet uptake")
    args = parser.parse_args()
    if min(args.seeds, args.pairs, args.epochs, args.cue_cases) <= 0:
        parser.error("all counts must be positive")
    print(json.dumps(experiment(args.seeds, args.pairs, args.epochs, args.cue_cases,
                               vesicles=args.vesicles, metabolism=args.metabolism), indent=2))


if __name__ == "__main__":
    main()

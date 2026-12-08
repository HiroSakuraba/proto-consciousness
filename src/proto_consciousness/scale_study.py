"""Matched warning and repair experiments for two regions at 32 and 512 nodes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from random import Random
import sys

from .adaptive_relay import Network
from .embodied_study import SIZE, Incident, acquire, matrices, region
from .tissue import Physiology
from .tissue_study import (
    FORECAST_PACKETS, METABOLIC_PHYSIOLOGY, METABOLISM, DiagnosisArm, WarningPackets,
    diagnostic_episode, summarize_diagnosis, warning_cases, warning_episode, warning_summary,
)
from .vesicles import IntakeRule, VesicleRule

DISTANCES = (4, 8, 12, 32, 64, 128)
LEADS = (8, 12, 24, 48)
SUPPORTED_SIZES = (SIZE, 512, 1024)
LONG_LIVED = replace(FORECAST_PACKETS, rule=VesicleRule(ttl=64))
WARNING_ARMS = {
    "wired": (False, None, METABOLISM.rate),
    "isolated_no_channel": (True, None, METABOLISM.rate),
    "isolated_no_production": (True, FORECAST_PACKETS, None),
    "isolated_native": (True, FORECAST_PACKETS, METABOLISM.rate),
    "isolated_legacy": (True, WarningPackets(energy=0.9), METABOLISM.rate),
    "isolated_long_lived": (True, LONG_LIVED, METABOLISM.rate),
    "isolated_funded_long_lived": (True, replace(LONG_LIVED, starting_sender_reserve=3.2), METABOLISM.rate),
}
DIAGNOSTIC_ARMS = {
    "wired": DiagnosisArm(METABOLIC_PHYSIOLOGY),
    "packet_option": DiagnosisArm(METABOLIC_PHYSIOLOGY, packets=True, payload_energy=0.9, intake=IntakeRule()),
    "local_only": DiagnosisArm(METABOLIC_PHYSIOLOGY, remote_enabled=False),
    "local_only_no_production": DiagnosisArm(Physiology(), remote_enabled=False),
}


def cross_region_endpoints(size: int, span: int, gateway: int) -> list[tuple[int, int]]:
    half = size // 2
    return [(site, witness) for site in range(half, size)
            for witness in sorted({(site + span) % size, (site - span) % size})
            if witness < half and gateway not in (site, witness)]


def diagnosis_cases(seed: int, pairs: int, size: int, gateway: int, spans: tuple[int, ...]) -> list[Incident]:
    choices = {span: cross_region_endpoints(size, span, gateway) for span in spans}
    rng = Random(seed + 817)
    cases = []
    for index in range(pairs):
        span = spans[index % len(spans)]
        site, witness = rng.choice(choices[span])
        # Balance the cause within each distance rather than assigning a
        # particular fault type to a distance.
        reading_seed = seed * 1000000 + spans[0] * 1000 + index
        incident = Incident(reading_seed, site, witness, (index // len(spans)) % 3, False)
        cases.extend((incident, replace(incident, declining=True)))
    return cases


def run_seed(seed: int, size: int, epochs: int, pairs: int, per_cell: int) -> dict:
    distances = tuple(span for span in DISTANCES if span < size // 2)
    adaptation, calibration, gateway = acquire(seed, epochs, size=size)
    learned = adaptation.network.links
    separated = {link for link in learned if region(link[0], size) == region(link[1], size)}
    model = matrices(calibration)
    spans_by_profile = {"near": distances[:3]}
    if len(distances) > 3:
        spans_by_profile["wide"] = distances[3:]
    diagnoses = {
        profile: {
            name: [
                diagnostic_episode(case, Network(size, learned), model, arm)
                for case in diagnosis_cases(seed, pairs, size, gateway, spans)
            ]
            for name, arm in DIAGNOSTIC_ARMS.items()
        }
        for profile, spans in spans_by_profile.items()
    }

    cases = warning_cases(seed, per_cell, gateway, size=size, distances=distances, leads=LEADS)
    warnings = {}
    for name, (detached, packets, rate) in WARNING_ARMS.items():
        warnings[name] = [
            (case, warning_episode(
                case, Network(size, separated if detached else learned),
                send_cue=name != "isolated_no_channel", clamp_boundary=False, turnover=False,
                packets=packets, site_production_rate=rate, trace_transport=True,
            ))
            for case in cases
        ]

    topology = {
        "nodes": size, "links": len(learned), "interregion_links": len(learned) - len(separated),
        "wire_length": adaptation.network.wire, "gateway_excluded_from_trials": gateway,
        "shortcuts_built": adaptation.shortcuts_built, "shortcuts_retired": adaptation.shortcuts_retired,
    }
    return {"seed": seed, "topology": topology, "example_links": sorted(learned),
            "diagnostics": diagnoses, "warnings": warnings}


def summarize_warnings(records: list[dict], size: int) -> tuple[dict, dict]:
    distances = tuple(span for span in DISTANCES if span < size // 2)
    warnings = {name: [item for record in records for item in record["warnings"][name]] for name in WARNING_ARMS}
    by_cell = {}
    for span in distances:
        by_cell[str(span)] = {}
        for lead in LEADS:
            by_cell[str(span)][str(lead)] = {
                arm: warning_summary([(case, row) for case, row in rows
                                       if case.separation == span and case.lead == lead])
                for arm, rows in warnings.items()
            }
    return {arm: warning_summary(rows) for arm, rows in warnings.items()}, by_cell


def summarize_size(records: list[dict], size: int) -> dict:
    profiles = records[0]["diagnostics"]
    warnings, warning_grid = summarize_warnings(records, size)
    diagnoses = {
        profile: {arm: summarize_diagnosis([
            row for record in records for row in record["diagnostics"][profile][arm]
        ]) for arm in DIAGNOSTIC_ARMS}
        for profile in profiles
    }
    return {
        "nodes": size,
        "diagnosis": diagnoses,
        "warning": warnings,
        "warning_grid": warning_grid,
        "example_topology": {"seed": records[0]["seed"], "edges": records[0]["example_links"]},
        "seeds": [
            {"seed": record["seed"], "topology": record["topology"],
             "diagnosis": {
                profile: {arm: summarize_diagnosis(rows) for arm, rows in arms.items()}
                for profile, arms in record["diagnostics"].items()
             },
             "warning": {arm: warning_summary(rows) for arm, rows in record["warnings"].items()}}
            for record in records
        ],
    }


def experiment(sizes: tuple[int, ...], seeds: int, epochs: int, pairs: int, per_cell: int, jobs: int = 1) -> dict:
    if not sizes or any(size not in SUPPORTED_SIZES for size in sizes):
        raise ValueError("Use the 32-node control or a 512- or 1024-node stress configuration")
    if min(seeds, epochs, pairs, jobs) < 1 or per_cell < 4:
        raise ValueError("Use positive counts and at least four warning cases per distance and lead")
    records: dict[int, list[dict]] = {size: [] for size in sizes}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run_seed, seed, size, epochs, pairs, per_cell): size
                   for size in sizes for seed in range(seeds)}
        for future in as_completed(futures):
            size = futures[future]
            result = future.result()
            records[size].append(result)
            print(f"Completed {size} nodes, seed {result['seed']}", file=sys.stderr, flush=True)
    return {
        "config": {"seeds": seeds, "epochs": epochs, "diagnostic_pairs_per_seed": pairs,
                   "warning_cases_per_seed_per_cell": per_cell, "lead_times": LEADS,
                   "native_ttl": FORECAST_PACKETS.rule.ttl, "extended_ttl": LONG_LIVED.rule.ttl,
                   "funded_sender_reserve": WARNING_ARMS["isolated_funded_long_lived"][1].starting_sender_reserve},
        "studies": {
            str(size): summarize_size(sorted(records[size], key=lambda result: result["seed"]), size)
            for size in sizes
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=SUPPORTED_SIZES, default=512)
    parser.add_argument("--with-32-control", action="store_true")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--cue-cases", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    sizes = tuple(dict.fromkeys((SIZE, args.size))) if args.with_32_control else (args.size,)
    result = experiment(sizes, args.seeds, args.epochs, args.pairs, args.cue_cases, args.jobs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

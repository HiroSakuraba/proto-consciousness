"""Test local repair records across twelve simulated disturbances."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
from itertools import product
import json
from random import Random
from statistics import mean

from .second_lesion_study import (
    ACK_COST, BRIDGE_ENDPOINT_COST, Body, Controller, DEADLINE, DEMAND, Layout, LOAD,
    OPTIONAL_VALUE, PRELUDE, PROBE_HOP_COST, SCOUT_COST, SOURCE, SUSTAINED, WIDTHS,
)
from .split_evidence_study import cluster_interval

TICKS = 40
TTL = 7
SAMPLE_TICKS = (1, 5)
POLICIES = ("bridge_fallback", "continuity", "latest", "record")
KINDS = ("depot", "detour", "endpoints")


@dataclass(frozen=True)
class Issue:
    name: str
    cut_backup: bool = False
    fuel: float | None = None
    retire: bool = False
    satiation: int = 0
    suppression: int = 0
    drop: float = 0.05
    flip: float = 0.05
    replay: bool = False


ISSUES = (
    Issue("short_detour"),
    Issue("severe_injury", cut_backup=True),
    Issue("low_energy", fuel=1.5),
    Issue("empty_depot", fuel=0.0),
    Issue("bridge_retirement", retire=True),
    Issue("satiation", satiation=16),
    Issue("packet_loss", cut_backup=True, drop=0.45),
    Issue("corrupt_replies", cut_backup=True, flip=0.35),
    Issue("delayed_replay", cut_backup=True, replay=True),
    Issue("light_anesthesia", cut_backup=True, suppression=6),
    Issue("deep_anesthesia", cut_backup=True, suppression=12),
    Issue("injury_and_low_energy", cut_backup=True, fuel=1.5, drop=0.25),
)


@dataclass(frozen=True)
class Receipt:
    kind: str
    request: int
    sampled: int
    value: bool


@dataclass
class Record:
    """Bounded observations indexed by kind, time and original request."""

    samples: deque[Receipt] = field(default_factory=lambda: deque(maxlen=12))
    rejected: int = 0

    def deliver(self, receipt: Receipt, tick: int) -> None:
        if not 0 <= tick - receipt.sampled <= TTL or any(row.request == receipt.request for row in self.samples):
            self.rejected += 1
            return
        self.samples.append(receipt)

    def evidence(self, kind: str, tick: int, *, corroborate: bool) -> bool | None:
        values = [row.value for row in sorted(self.samples, key=lambda row: row.sampled)
                  if row.kind == kind and tick - row.sampled <= TTL]
        if not values:
            return None
        if not corroborate:
            return values[-1]
        balance = sum(1 if value else -1 for value in values)
        return True if balance > 0 else False if balance < 0 else None


def measurements(body: Body) -> dict[str, bool]:
    a, b = body.layout.lanes["backup"][-3:-1]
    return {"depot": body.supply >= SUSTAINED * DEMAND,
            "detour": b in body.graph.neighbors[a],
            "endpoints": (body.ports[SOURCE] >= ACK_COST + BRIDGE_ENDPOINT_COST
                          and body.ports[LOAD] >= SCOUT_COST + BRIDGE_ENDPOINT_COST)}


def transmit(body: Body, issue: Issue, tick: int, seed: int, kinds: tuple[str, ...],
             pending: dict[int, list[Receipt]]) -> float:
    # The load prepays request and reply over an independent diagnostic channel.
    cost = 0.0
    for index, kind in enumerate(KINDS):
        if kind not in kinds or body.ports[LOAD] < 2 * PROBE_HOP_COST:
            continue
        body.ports[LOAD] -= 2 * PROBE_HOP_COST
        cost += 2 * PROBE_HOP_COST
        rng = Random((seed + 7919) * 65537 + tick * 97 + index)
        draw = rng.random()
        request = Receipt(kind, tick * len(KINDS) + index, tick,
                          measurements(body)[kind] ^ (issue.drop <= draw < issue.drop + issue.flip))
        if draw >= issue.drop:
            delay = (2, 3, 2)[index] + (2 if issue.replay and tick != 1 else 0)
            pending.setdefault(tick + delay, []).append(request)
            if issue.replay:
                pending.setdefault(tick + TTL + 1, []).append(request)
    return cost


def trial(seed: int, width: int, issue: Issue, policy: str) -> dict:
    body = Body(Layout.make(seed, width))
    for _ in range(PRELUDE):
        body.advance()
    removed = 0.0
    if issue.fuel is not None:
        removed = body.supply - issue.fuel
        body.supply = issue.fuel
    if issue.retire:
        body.built = True
        body.selected = "bridge"
        removed += body.ports[SOURCE]
        body.ports[SOURCE] = 0.0
    elif not issue.satiation:
        body.cut("trunk")
        body.cut("near")
        if issue.cut_backup:
            body.cut("backup")

    record = Record()
    pending: dict[int, list[Receipt]] = {}
    fallback = Controller(mode="bridge_then_detour")
    first_miss = None
    first_diagnosis = None
    scouted = False
    confirmed_low = False
    offered = []
    dry_while_satiated = 0
    decisions = []
    report_log = []
    repair_receipts = []
    for tick in range(TICKS):
        demand = 0.0 if tick < issue.satiation else DEMAND
        offered.append(demand)
        receipts = pending.pop(tick, ())
        for receipt in receipts:
            before = record.rejected
            record.deliver(receipt, tick)
            report_log.append({**asdict(receipt), "arrived": tick, "accepted": record.rejected == before})
        remote = sum(body.rows[-1]["received"].values())
        request = scout = False
        cost = 0.0
        if demand and tick > issue.satiation and tick >= issue.suppression:
            if policy == "bridge_fallback":
                request, scout, _ = fallback.act(tick, remote, None)
            elif remote < 0.90 * DEMAND:
                if first_miss is None:
                    first_miss = tick
                    if first_diagnosis is None:
                        first_diagnosis = tick
                    request = True
                    repair_receipts.append({"requested": tick, "expected_by": tick + 9, "received": None})
                age = tick - first_miss
                if tick - first_diagnosis + 1 in SAMPLE_TICKS:
                    kinds = ("detour",) if policy == "continuity" else KINDS
                    cost = transmit(body, issue, tick, seed, kinds, pending)
                evidence = {kind: record.evidence(kind, tick, corroborate=policy == "record") for kind in KINDS}
                low = evidence["depot"] is False
                unavailable = evidence["endpoints"] is False
                if policy == "record":
                    # Two recent samples can set or reverse the depot veto.
                    votes = [row.value for row in record.samples if row.kind == "depot" and tick - row.sampled <= TTL]
                    if votes.count(False) >= 2 and evidence["depot"] is False:
                        confirmed_low = True
                    if votes.count(True) >= 2 and evidence["depot"] is True:
                        confirmed_low = False
                    low |= confirmed_low
                severe = evidence["detour"] is False and (policy == "continuity" or evidence["depot"] is True)
                scout = not scouted and not unavailable and not low and (severe or age >= 9)
                scouted |= scout
                if request or scout or receipts:
                    decisions.append({"tick": tick, "request": request, "scout": scout, "evidence": evidence})
            else:
                if first_miss is not None:
                    repair_receipts[-1]["received"] = tick
                first_miss = None
                confirmed_low = False
        body.advance(request=request, scout=scout, demand=demand)
        if not demand:
            dry_while_satiated += sum(body.rows[-1]["received"].values()) < 0.90 * DEMAND
        body.rows[-1]["costs"]["diagnosis"] = cost
        if tick == 0:
            body.rows[-1]["costs"]["disturbance"] = removed

    rows = body.rows[PRELUDE:]
    active = [row for row, demand in zip(rows, offered, strict=True) if demand]
    recovery = next((i + 1 for i in range(len(active) - SUSTAINED + 1)
                     if all(row["service"] >= 0.9 * DEMAND for row in active[i:i + SUSTAINED])), None)
    service = sum(row["service"] for row in rows)
    costs = {key: sum(row["costs"].get(key, 0.0) for row in rows)
             for key in rows[0]["costs"]}
    net = service - sum(value for key, value in costs.items() if key != "disturbance")
    net -= OPTIONAL_VALUE * sum(row["deferred"] for row in rows)
    return {"seed": seed, "width": width, "issue": issue.name, "policy": policy,
            "service": service, "offered": sum(offered), "net": net, "timely": recovery is not None and recovery <= DEADLINE,
            "recovery": recovery, "costs": costs, "rejected": record.rejected,
            "dry_while_satiated": dry_while_satiated, "first_remote": sum(rows[0]["received"].values()),
            "decisions": decisions, "reports": report_log, "repair_receipts": repair_receipts,
            "scouts": sum(row["scout"] for row in rows), "energy_error": body.ledger_error()}


def study(seeds: int, start: int) -> dict:
    cases = [trial(seed, width, issue, policy)
             for seed, width, issue, policy in product(range(start, start + seeds), WIDTHS, ISSUES, POLICIES)]
    summary = {}
    for issue in ISSUES:
        summary[issue.name] = {}
        for policy in POLICIES:
            rows = [row for row in cases if row["issue"] == issue.name and row["policy"] == policy]
            summary[issue.name][policy] = {"net": mean(row["net"] for row in rows),
                                           "timely": sum(row["timely"] for row in rows), "trials": len(rows),
                                           "scouts": sum(row["scouts"] for row in rows),
                                           "rejected": sum(row["rejected"] for row in rows)}
    comparisons = {}
    for baseline in POLICIES[:-1]:
        differences = {}
        for row in cases:
            if row["policy"] in ("record", baseline):
                differences.setdefault(row["seed"], {}).setdefault(row["policy"], []).append(row["net"])
        changes = [mean(group["record"]) - mean(group[baseline]) for group in differences.values()]
        comparisons[baseline] = {"gain": mean(changes), "interval_95": cluster_interval(changes)}
    deadline_regressions = [issue for issue, stats in summary.items()
                            if stats["record"]["timely"] < stats["bridge_fallback"]["timely"]]
    fitness = {"deadline_regressions": deadline_regressions,
               "passes": not deadline_regressions and comparisons["bridge_fallback"]["gain"] > 0}
    return {"study": "organism_diagnostics", "start_seed": start, "seeds": seeds, "widths": WIDTHS,
            "max_energy_error": max(row["energy_error"] for row in cases),
            "summary": summary, "record_comparisons": comparisons, "fitness": fitness, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--start", type=int, default=1600)
    args = parser.parse_args()
    if args.seeds < 1 or args.start < 0:
        parser.error("use a positive seed count and a nonnegative starting seed")
    print(json.dumps(study(args.seeds, args.start), allow_nan=False))


if __name__ == "__main__":
    main()

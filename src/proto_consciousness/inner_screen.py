"""Stage E Inner Screen Workspace (Ramstead) and Stage F Flexible Access Suite.

Implements two concrete subclasses of ``future.Workspace`` and
``future.AccessSuite`` without breaking the existing Stage E/F stub contract in
``future.py``:

1. ``InnerScreenWorkspace`` (Ramstead's Inner Screen Model):
   - Patches compete for a single global bottleneck slot using
     ``score = urgency * precision * slow_wave_gate``.
   - When the winning coalition exceeds ``ignition_threshold``, it triggers a
     global **ignition** (``BroadcastRecord``) and executes **covert mental
     action**—nonlinearly re-weighting ``g`` (channel precision & plasticity)
     across the organism.
   - Includes **self-vs.-world attribution** (Stage D scaled to tissue):
     distinguishes an internal brownout (local reserve/inlet drop while
     corroborating neighbors remain healthy) from a world shock (correlated
     multi-patch drop), and abstains when evidence is ambiguous.

2. ``FlexibleAccessSuite`` (Stage F access consciousness):
   - Verifies that the *exact same* ignited ``BroadcastRecord`` flexibly drives
     three distinct downstream consumers without per-task hardcoded wiring:
     (a) anticipatory metabolic preparation,
     (b) dynamic shortcut/relay waking, and
     (c) diagnostic attribution / abstention reporting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .emergent_waves import FastBurst, WaveTissue
from .front_study import ANNOUNCED_LOAD, WIDTH, SheetNetwork, sheet_links
from .future import AccessSuite, Workspace
from .tissue import Metabolism, Physiology
from .vesicles import IntakeRule, VesicleChannel

IGNITION_THRESHOLD = 0.28
COVERT_WEIGHT_BOOST = 0.18
COVERT_ETA_BOOST = 0.15


@dataclass(frozen=True)
class PatchProposal:
    """Candidate report competing for entry onto the global inner screen."""

    patch_id: int
    origin: int
    kind: str  # "shortage", "brownout", "world_shock", "link_fault"
    urgency: float
    precision: float
    wave_gate: float
    neighbor_healthy: bool | None = None
    load: float = ANNOUNCED_LOAD
    due: int = 10


@dataclass(frozen=True)
class BroadcastRecord:
    """Low-bandwidth global broadcast emitted on inner-screen ignition."""

    tick: int
    patch_id: int
    origin: int
    kind: str
    score: float
    attribution: str  # "internal_brownout", "world_shock", "ambiguous_abstain"
    load: float
    due: int


def infer_self_vs_world(proposal: PatchProposal) -> str:
    """Tissue-scale Stage D attribution: internal brownout vs. external world shock."""
    if proposal.neighbor_healthy is None:
        return "ambiguous_abstain"
    if proposal.neighbor_healthy and proposal.kind in ("brownout", "link_fault"):
        return "internal_brownout"
    if not proposal.neighbor_healthy:
        return "world_shock"
    if proposal.kind == "shortage" and proposal.urgency >= 0.45:
        return "world_shock"
    return "ambiguous_abstain"


@dataclass
class InnerScreenWorkspace(Workspace):
    """One-slot precision-weighted global workspace with covert mental action."""

    ignition_threshold: float = IGNITION_THRESHOLD
    history: list[BroadcastRecord] = field(default_factory=list)
    ignitions: int = 0
    abstentions: int = 0

    def contest(self, reports: list[PatchProposal], tick: int = 0) -> list[BroadcastRecord]:
        if not reports:
            return []
        scored = [
            (r.urgency * r.precision * r.wave_gate, r)
            for r in reports
        ]
        best_score, winner = max(scored, key=lambda pair: (pair[0], -pair[1].patch_id))
        if best_score < self.ignition_threshold:
            return []
        attribution = infer_self_vs_world(winner)
        if attribution == "ambiguous_abstain":
            self.abstentions += 1
        record = BroadcastRecord(
            tick=tick,
            patch_id=winner.patch_id,
            origin=winner.origin,
            kind=winner.kind,
            score=best_score,
            attribution=attribution,
            load=winner.load,
            due=winner.due,
        )
        self.ignitions += 1
        self.history.append(record)
        return [record]

    def apply_covert_action(self, body: WaveTissue, broadcast: BroadcastRecord) -> dict:
        """Broadcast to multiple consumers and nonlinearly modulate g (covert action)."""
        consumers_fired: dict[str, bool | str] = {
            "covert_precision_modulated": False,
            "metabolic_preparation": False,
            "relay_woken": False,
            "diagnostic_report": broadcast.attribution,
        }
        # 1. Covert mental action: boost message/contact precision & plasticity on target patch.
        body.apply_covert_precision(
            broadcast.patch_id,
            weight_boost=COVERT_WEIGHT_BOOST,
            eta_boost=COVERT_ETA_BOOST,
        )
        consumers_fired["covert_precision_modulated"] = True

        # 2. Consumer A: anticipatory metabolic preparation + wave burst broadcast.
        if broadcast.attribution == "world_shock" and broadcast.due > body.tick:
            prepared = body.prepare(
                broadcast.origin, broadcast.load, broadcast.due - body.tick
            )
            body.inject_burst(
                broadcast.origin,
                FastBurst("shortage", broadcast.origin, broadcast.load, broadcast.due, ttl=6),
            )
            consumers_fired["metabolic_preparation"] = bool(prepared)

        # 3. Consumer B: dynamic relay/shortcut waking (prepare first available contact).
        if broadcast.attribution in ("world_shock", "internal_brownout"):
            source = broadcast.origin
            if source != body.network.failed:
                for neighbor in sorted(body.network.neighbors[source]):
                    link = (min(source, neighbor), max(source, neighbor))
                    if neighbor == body.network.failed or body._awake(link):
                        continue
                    wakes_before = body.wake_count
                    body._prepare_link(source, neighbor, link)
                    if body.wake_count > wakes_before:
                        consumers_fired["relay_woken"] = True
                        break

        return consumers_fired


class FlexibleAccessSuite(AccessSuite):
    """Stage F test suite verifying flexible multi-consumer readout & self-vs.-world attribution."""

    def run(self, name: str = "all") -> dict:
        size = 512
        center = size // 2 + WIDTH * 3 + 12
        links = sheet_links(size) | {(center, center + 2), (center + 1, center + 3)}
        body = WaveTissue(
            SheetNetwork(size, links),
            1,
            False,
            physiology=Physiology(metabolism=Metabolism()),
            site=center,
            witness=center - 4 * WIDTH,
            channel=VesicleChannel(42),
            intake=IntakeRule(),
        )
        ws = InnerScreenWorkspace()

        # Case 1: World shock (correlated neighbor drop) -> ignites and fires all 3 consumers.
        world_prop = PatchProposal(
            patch_id=1,
            origin=center,
            kind="shortage",
            urgency=0.80,
            precision=0.85,
            wave_gate=0.90,
            neighbor_healthy=False,
            load=ANNOUNCED_LOAD,
            due=10,
        )
        world_bcast = ws.contest([world_prop], tick=1)
        world_actions = ws.apply_covert_action(body, world_bcast[0]) if world_bcast else {}

        # Case 2: Internal brownout (healthy neighbor) -> attributed internally, wakes relay,
        # does NOT trigger unnecessary external-shock preparation.
        brownout_prop = PatchProposal(
            patch_id=1,
            origin=center + 1,
            kind="brownout",
            urgency=0.75,
            precision=0.85,
            wave_gate=0.90,
            neighbor_healthy=True,
            load=ANNOUNCED_LOAD,
            due=10,
        )
        brownout_bcast = ws.contest([brownout_prop], tick=2)
        brownout_actions = ws.apply_covert_action(body, brownout_bcast[0]) if brownout_bcast else {}

        # Case 3: Ambiguous shortfall (no neighbor corroboration) -> abstains.
        ambig_prop = PatchProposal(
            patch_id=1,
            origin=center + 2,
            kind="shortage",
            urgency=0.70,
            precision=0.85,
            wave_gate=0.90,
            neighbor_healthy=None,
            load=ANNOUNCED_LOAD,
            due=10,
        )
        ambig_bcast = ws.contest([ambig_prop], tick=3)
        ambig_actions = ws.apply_covert_action(body, ambig_bcast[0]) if ambig_bcast else {}

        # Case 4: Anesthesia / closed wave gate suppresses ignition entirely.
        gated_out = PatchProposal(
            patch_id=1,
            origin=center,
            kind="shortage",
            urgency=0.80,
            precision=0.85,
            wave_gate=0.10,
            neighbor_healthy=False,
        )
        suppressed = ws.contest([gated_out], tick=4)

        results = {
            "world_shock": {
                "ignited": bool(world_bcast),
                "attribution": world_bcast[0].attribution if world_bcast else None,
                "consumers": world_actions,
            },
            "internal_brownout": {
                "ignited": bool(brownout_bcast),
                "attribution": brownout_bcast[0].attribution if brownout_bcast else None,
                "consumers": brownout_actions,
            },
            "ambiguous_shortfall": {
                "ignited": bool(ambig_bcast),
                "attribution": ambig_bcast[0].attribution if ambig_bcast else None,
                "consumers": ambig_actions,
            },
            "closed_wave_gate_suppressed": not bool(suppressed),
            "total_ignitions": ws.ignitions,
            "total_abstentions": ws.abstentions,
            "energy_error": body.energy_error,
        }
        return results if name == "all" else {name: results[name]}

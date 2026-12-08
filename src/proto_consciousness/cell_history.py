"""Local clocks, predictive state, and a paid event log for sheet tissue."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import ceil
from random import Random
from statistics import mean

from .front_study import INFLOW_FRACTION, STRESS_TICKS, SheetTissue, sheet_distance
from .tissue import NODE_ALARM, REGION_SIZE, PREPARED_INFLOW

HALF_CYCLE = 24
PERIOD = 2 * HALF_CYCLE
SAMPLE_PHASE = 15
TRACE_LIFETIME = 19
NOTE_CAPACITY = 32
NOTE_LIFETIME = 12 * PERIOD
READ_COST = 0.025
WRITE_COST = 0.020
HOP_COST = 0.016
MAX_HOPS = 8


@dataclass
class CellClock:
    phase: float
    rate: float
    was_light: bool = False

    def advance(self, light: bool) -> float:
        previous = self.phase
        self.phase = (self.phase + self.rate) % PERIOD
        if light and not self.was_light:
            self.phase = 0.0
        self.was_light = light
        return previous

    def crossed(self, previous: float, phase: int) -> bool:
        travelled = (self.phase - previous) % PERIOD
        return 0 < (phase - previous) % PERIOD <= travelled <= self.rate + 1e-9

    @property
    def context(self) -> int:
        return int(self.phase >= HALF_CYCLE)


@dataclass(frozen=True)
class Note:
    tick: int
    kind: str
    phase: int
    peer: int
    value: float


@dataclass(frozen=True)
class CueTrace:
    tick: int
    context: int


@dataclass
class Prediction:
    after_cue: float = 0.5
    background: float = 0.5
    cue_count: int = 0
    background_count: int = 0
    onset: float = 0.0
    load: float = 0.0
    peer: int | None = None

    def learn(self, signal: StressReport, peer: int, cued: bool) -> None:
        rate = 0.12
        outcome = signal.onset is not None
        if cued:
            self.cue_count += 1
            self.after_cue += rate * (outcome - self.after_cue)
        else:
            self.background_count += 1
            self.background += rate * (outcome - self.background)
        if signal.onset is not None:
            weight = 1.0 if self.peer != peer else rate
            self.onset += weight * (signal.onset - self.onset)
            self.load += weight * (signal.load - self.load)
            self.peer = peer


@dataclass
class CellHistory:
    clock: CellClock
    trace: CueTrace | None = None
    predictions: list[Prediction] = field(default_factory=lambda: [Prediction(), Prediction()])
    notes: deque[Note] = field(default_factory=lambda: deque(maxlen=NOTE_CAPACITY))
    last_inlet_low: bool = False
    local_onset: float | None = None
    last_reserve_low: bool = False


@dataclass(frozen=True)
class HistoryOptions:
    phase_context: bool = True
    trace: bool = True
    stress: bool = True
    scratchpad: bool = True


@dataclass(frozen=True)
class StressReport:
    onset: float | None
    load: float = 0.0


@dataclass(frozen=True)
class Preparation:
    due: int
    load: float


@dataclass(frozen=True)
class ContactFrame:
    origin: int
    target: int
    at: int
    remaining: int
    payload: StressReport | Preparation | None


@dataclass
class HistoryTissue(SheetTissue):
    reporter: int = -1
    clock_seed: int = 0
    options: HistoryOptions = field(default_factory=HistoryOptions)
    light: bool = False
    cells: list[CellHistory] = field(init=False)
    frames: list[ContactFrame] = field(default_factory=list, init=False)
    preparation_until: dict[int, int] = field(default_factory=dict, init=False)
    reads: int = field(default=0, init=False)
    writes: int = field(default=0, init=False)
    history_energy: float = field(default=0.0, init=False)
    contact_hops: int = field(default=0, init=False)
    forecasts_sent: int = field(default=0, init=False)
    forecasts_applied: int = field(default=0, init=False)
    reports_read: int = field(default=0, init=False)
    cues_opened: int = field(default=0, init=False)
    latest_decision: dict | None = field(default=None, init=False)
    reporter_work: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if (not 0 <= self.reporter < self.network.size or self.reporter == self.site
                or self.patch_of(self.reporter) != self.patch_of(self.site)):
            raise ValueError("The reporter and cue receiver must occupy distinct sites in one sheet")
        rng = Random(self.clock_seed)
        self.cells = [CellHistory(CellClock(rng.uniform(0, PERIOD), rng.uniform(0.997, 1.003)))
                      for _ in range(self.network.size)]

    def inlet_fraction(self, node: int) -> float:
        return INFLOW_FRACTION if node in self.stressed else 1.0

    def apply_load(self, node: int, amount: float) -> float:
        if node == self.reporter:
            self.reporter_work += amount
        return super().apply_load(node, amount)

    def ambient_inflow(self, node: int, patch: int) -> float:
        # Keep the established stressed inlet. Darkness also reduces incoming
        # energy, and the dawn signal is sensed locally by the clock.
        return super().ambient_inflow(node, patch) * (1.0 if self.light else 0.95)

    def _context(self, clock: CellClock) -> int:
        return clock.context if self.options.phase_context else 0

    def replace_nodes(self, nodes: tuple[int, ...]) -> None:
        super().replace_nodes(nodes)
        replaced = set(nodes)
        for node in replaced:
            self.cells[node] = CellHistory(CellClock(0.0, self.cells[node].clock.rate, was_light=self.light))
            self.preparation_until.pop(node, None)
        self.frames = [frame for frame in self.frames if not replaced.intersection((frame.origin, frame.at, frame.target))]

    def write_note(self, node: int, kind: str, peer: int, value: float) -> None:
        if self.options.scratchpad and self.pay_at(node, WRITE_COST):
            cell = self.cells[node]
            cell.notes.append(Note(self.tick, kind, self._context(cell.clock), peer, value))
            self.writes += 1
            self.history_energy += WRITE_COST

    def read_notes(self, node: int, kind: str, phase: int, peer: int) -> tuple[Note, ...]:
        if not self.options.scratchpad or not self.pay_at(node, READ_COST):
            return ()
        self.reads += 1
        self.history_energy += READ_COST
        return tuple(note for note in reversed(self.cells[node].notes)
                     if self.tick - note.tick <= NOTE_LIFETIME and note.kind == kind
                     and note.phase == phase and note.peer == peer)[:3]

    def _hop(self, frame: ContactFrame) -> bool:
        if frame.remaining == 0 or frame.at == self.network.failed:
            return False
        distance = sheet_distance(frame.at, frame.target)
        next_hop = next((node for node in self.baseline_contacts[frame.at]
                         if node != self.network.failed and sheet_distance(node, frame.target) < distance), None)
        if next_hop is None:
            return False
        sender_cost = HOP_COST / 2
        if min(self.node_reserves[frame.at], self.node_reserves[next_hop]) < sender_cost:
            return False
        self.pay_at(frame.at, sender_cost)
        self.pay_at(next_hop, sender_cost)
        self.contact_hops += 1
        self.frames.append(ContactFrame(frame.origin, frame.target, next_hop, frame.remaining - 1, frame.payload))
        return True

    def _read_report(self, sender: int, report: StressReport) -> None:
        cell = self.cells[self.site]
        context = self._context(cell.clock)
        trace = cell.trace
        cued = trace is not None and trace.context == cell.clock.context and self.tick - trace.tick <= TRACE_LIFETIME
        cell.trace = None
        cell.predictions[context].learn(report, sender, cued)
        self.reports_read += 1
        self.write_note(self.site, "cue_outcome" if cued else "background_outcome", sender,
                        float(report.onset is not None))

    def _receive_cue(self) -> None:
        self.cues_opened += 1
        cell = self.cells[self.site]
        if self.options.trace:
            cell.trace = CueTrace(self.tick, cell.clock.context)
        self.write_note(self.site, "cue", self.witness, 1.0)
        context = self._context(cell.clock)
        prediction = cell.predictions[context]
        peer = prediction.peer
        risk = prediction.after_cue
        recent = self.read_notes(self.site, "cue_outcome", context, peer) if peer is not None else ()
        if len(recent) >= 2:
            risk = 0.35 * risk + 0.65 * mean(note.value for note in recent)
        self.latest_decision = {"context": context, "risk": risk, "background": prediction.background,
                                "recent_outcomes": len(recent), "sent": False}
        if peer is None or prediction.cue_count < 2 or risk < 0.63 or risk - prediction.background < 0.16:
            return
        lead = ceil(prediction.onset - cell.clock.phase % HALF_CYCLE)
        if lead <= sheet_distance(self.site, peer):
            return
        frame = ContactFrame(self.site, peer, self.site, MAX_HOPS, Preparation(self.tick + lead, prediction.load))
        if self._hop(frame):
            self.forecasts_sent += 1
            self.latest_decision["sent"] = True
            self.write_note(self.site, "forecast", peer, risk)

    def advance(self, *, conserving: bool = False) -> None:
        self.advance_history(self.light, conserving=conserving)

    def advance_history(self, light: bool, *, sample: bool = True, conserving: bool = False) -> None:
        """Advance physiology and then sense, relay, and act at the local boundary."""
        self.light = light
        for node, expiry in tuple(self.preparation_until.items()):
            if self.tick + 1 >= expiry:
                self.prepared.discard(node)
                del self.preparation_until[node]
        super().advance(conserving=conserving)
        reporter_phase = self.cells[self.reporter].clock.phase
        for node, cell in enumerate(self.cells):
            cell.clock.advance(light)
            if cell.trace is not None and self.tick - cell.trace.tick > TRACE_LIFETIME:
                cell.trace = None
            while cell.notes and self.tick - cell.notes[0].tick > NOTE_LIFETIME:
                cell.notes.popleft()
            low = self.node_reserves[node] < NODE_ALARM
            if low and not cell.last_reserve_low:
                self.write_note(node, "low_reserve", node, self.node_reserves[node])
            cell.last_reserve_low = low

        pending, self.frames = self.frames, []
        for frame in pending:
            if frame.at == self.network.failed:
                continue
            if frame.at != frame.target:
                self._hop(frame)
            elif isinstance(frame.payload, StressReport) and sample:
                self._read_report(frame.origin, frame.payload)
            elif isinstance(frame.payload, Preparation):
                if self.prepare(frame.at, frame.payload.load, frame.payload.due - self.tick):
                    self.preparation_until[frame.at] = frame.payload.due + STRESS_TICKS
                    self.forecasts_applied += 1
                    self.write_note(frame.at, "prepared", frame.origin, frame.payload.load)

        reporter = self.cells[self.reporter]
        low_inlet = self.inlet_fraction(self.reporter) < 0.5
        if low_inlet and not reporter.last_inlet_low:
            reporter.local_onset = reporter.clock.phase % HALF_CYCLE
            self.write_note(self.reporter, "inlet_drop", self.reporter, self.inlet_fraction(self.reporter))
        reporter.last_inlet_low = low_inlet
        if any(reporter.clock.crossed(reporter_phase, mark) for mark in (SAMPLE_PHASE, HALF_CYCLE + SAMPLE_PHASE)):
            if sample:
                inlet_loss = self.inflow_local[self.reporter] * (1.0 - self.inlet_fraction(self.reporter))
                # Extrapolate the current local work demand and inlet loss. The
                # reported onset comes from the local sensor, even if reserves held.
                report = StressReport(reporter.local_onset if low_inlet else None,
                                      STRESS_TICKS * (self.reporter_work + inlet_loss))
                payload = report if self.options.stress else None
                # The control without stress information pays to route an empty frame.
                self._hop(ContactFrame(self.reporter, self.site, self.reporter, MAX_HOPS, payload))
            reporter.local_onset = None
        self.reporter_work = 0.0

        for token, (offer, _) in tuple(self.channel.received.items()):
            if offer.recipient == self.site and offer.signal == ("conditioning", "cue"):
                del self.channel.received[token]
                self._receive_cue()

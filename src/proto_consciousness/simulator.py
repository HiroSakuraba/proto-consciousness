"""Discrete-tick reference simulator.

Synchronous tick, matching the design's reference order:

1. Settle in-flight transfers that have come due, and deliver messages whose
   delivery tick has arrived. Fold delivered evidence into the posterior.
2. Observe a noisy local reading from the pre-action body.
3. Update the viability forecast ``D`` and, unless g is clamped, the
   modulatory state.
4. Choose actions from that snapshot (or accept actions the experiment forces).
5. Resolve transfer requests together, scaling outflows to stock.
6. Apply costs, transfers, heat, and uptake.
7. Queue probe messages and fold the acting unit's own new observation.
8. Record the ledger, provenance, and distress-time.

An asynchronous schedule applies each unit's transfers immediately in a
seeded order. It is a second condition, not the reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bayes import (
    PRIOR,
    Evidence,
    fold_evidence,
    sample_symbol,
)
from .contract import (
    ACTION_COST,
    ACTOR_ID,
    BASAL_COST,
    CHANNEL_NAMES,
    ETA,
    G_REST,
    HIGH_URGENCY,
    LATTICE_COLS,
    LATTICE_N,
    LATTICE_ROWS,
    MOVE_COST,
    N_CHANNELS,
    N_G,
    RELAY_HANDLING,
    SENSOR_ID,
    SIGMA_E,
    SIGMA_T,
    T_AMBIENT,
    W_CONTACT,
    W_INTERO,
    W_MESSAGE,
    WINDOW_CELL,
)
from .future import LearningTrack, Workspace
from .messages import Message, MessageQueue
from .modulation import advance_deterioration, blend_trace, modulation_target, update_g
from .physics import (
    InFlight,
    Ledger,
    TransferRequest,
    antisymmetric_residual,
    heat_exchange_flows,
    monitor_urgency,
    resolve_transfers,
    step_heat,
    take_up,
)
from .policy import Forecast, choose
from .routing import edge_open, neighbors, next_hop


PROBE_CHANNEL = {
    "move": W_CONTACT,
    "probe_ext": W_CONTACT,
    "probe_precise": W_CONTACT,
    "probe_int": W_INTERO,
    "request_remote": W_MESSAGE,
}


@dataclass
class Unit:
    id: int
    E: float
    T: float
    cell: int = 0
    g: np.ndarray = field(default_factory=lambda: G_REST.copy())
    posterior: np.ndarray = field(default_factory=lambda: PRIOR.copy())
    trace: np.ndarray = field(default_factory=lambda: PRIOR.copy())
    reliability: np.ndarray = field(default_factory=lambda: np.ones(N_CHANNELS))
    expected_unc: np.ndarray = field(default_factory=lambda: np.zeros(N_CHANNELS))
    unexpected_unc: np.ndarray = field(default_factory=lambda: np.zeros(N_CHANNELS))
    deterioration: float = 0.0
    D: float = 0.0
    g_mode: str = "free"
    g_clamp: np.ndarray = field(default_factory=lambda: G_REST.copy())
    distress_time: int = 0
    distress_unresolved: int = 0
    unexplained: bool = False
    last_marginal: float = 1.0
    corroboration: float = 0.0
    forecast: Forecast = field(default_factory=Forecast)
    move_toward: int | None = None
    seen_evidence: set[tuple[int, int]] = field(default_factory=set)
    last_obs: dict | None = None
    track_reliability: bool = False

    def __post_init__(self) -> None:
        self.g = np.array(self.g, dtype=float).copy()
        self.g_clamp = np.array(self.g_clamp, dtype=float).copy()
        self.posterior = np.array(self.posterior, dtype=float).copy()
        self.trace = np.array(self.trace, dtype=float).copy()
        if self.g.shape != (N_G,):
            raise ValueError("g must have 6 components")


@dataclass
class Arena:
    cause: str = "obstruction"
    causes: dict[int, str] | None = None
    heat_leak: float = 0.0
    deterministic_obs: bool = True
    blocked_edges: frozenset[tuple[int, int]] = field(default_factory=frozenset)
    rows: int = LATTICE_ROWS
    cols: int = LATTICE_COLS
    window_cell: int = WINDOW_CELL
    actor_id: int = ACTOR_ID
    sensor_id: int = SENSOR_ID
    source: float = 1_000.0
    sigma_e: float = SIGMA_E
    sigma_t: float = SIGMA_T
    force_symbol: dict[tuple[int, str], str] | None = None
    auto_answer_requests: bool = True

    def cause_for(self, unit_id: int) -> str:
        if self.causes and unit_id in self.causes:
            return self.causes[unit_id]
        return self.cause


@dataclass
class StepRecord:
    tick: int
    energies: list[float]
    heats: list[float]
    urgency: list[float]
    actions: dict[int, str]
    g: list[np.ndarray]
    posteriors: list[np.ndarray]
    distress: list[int]
    ledger_error: float
    transfer_imbalance: float
    comm_spent: float


def make_unit(
    uid: int,
    *,
    energy: float = 40.0,
    heat: float = T_AMBIENT,
    cell: int | None = None,
    g_mode: str = "free",
    g: np.ndarray | None = None,
    forecast: Forecast | None = None,
) -> Unit:
    state = G_REST.copy() if g is None else np.array(g, dtype=float).copy()
    unit = Unit(
        id=uid,
        E=float(energy),
        T=float(heat),
        cell=uid if cell is None else cell,
        g=state,
        g_mode=g_mode,
        g_clamp=state.copy(),
        forecast=forecast if forecast is not None else Forecast(),
    )
    return unit


class Simulator:
    def __init__(
        self,
        units: list[Unit],
        arena: Arena | None = None,
        *,
        seed: int = 0,
        schedule: str = "sync",
        distress_cap: int = 12,
    ) -> None:
        if schedule not in ("sync", "async"):
            raise ValueError(schedule)
        if any(unit.id != i for i, unit in enumerate(units)):
            raise ValueError("unit ids must be 0..n-1 in list order; transfers and heat use that index")
        self.units = units
        self.arena = arena if arena is not None else Arena()
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.schedule = schedule
        self.tick = 0
        self.distress_cap = distress_cap
        self.capped = False
        self.ledger = Ledger(source=float(self.arena.source))
        self.queue = MessageQueue()
        self.records: list[StepRecord] = []
        self.provenance: list[dict] = []
        self.workspace = Workspace()
        self.workspace_calls = 0
        self.learning_track: LearningTrack | None = None
        self.learning_declined = False
        self.async_order: list[int] | None = None
        self.comm_spent = 0.0
        self._anchor = self.ledger.energy_total(self._energies())
        # Pending auto-probes triggered by a delivered request: unit id -> dest to reply to.
        self._probe_requests: dict[int, int] = {}

    def _energies(self) -> np.ndarray:
        return np.array([u.E for u in self.units], dtype=float)

    def _heats(self) -> np.ndarray:
        return np.array([u.T for u in self.units], dtype=float)

    def conservation_error(self) -> float:
        return float(self.ledger.energy_total(self._energies()) - self._anchor)

    def collective_distress(self) -> int:
        return int(sum(u.distress_time for u in self.units))

    def observe(self, unit: Unit) -> dict:
        """Noisy local reading. The hidden cause is not part of the packet."""
        e_hat = float(unit.E + self.rng.normal(0.0, self.arena.sigma_e)) if self.arena.sigma_e > 0 else float(unit.E)
        t_hat = float(unit.T + self.rng.normal(0.0, self.arena.sigma_t)) if self.arena.sigma_t > 0 else float(unit.T)
        contact = 1 if self.arena.cause_for(unit.id) == "obstruction" else 0
        packet = {
            "tick": self.tick,
            "unit": unit.id,
            "E_hat": e_hat,
            "T_hat": t_hat,
            "contact": contact,
            "provenance": "sensor",
        }
        unit.last_obs = packet
        self.provenance.append(dict(packet))
        return packet

    def _update_modulation(self, unit: Unit) -> None:
        d_new = monitor_urgency(unit.E, unit.T, self.arena.heat_leak)
        delta = d_new - unit.D
        unit.D = d_new
        unit.deterioration = advance_deterioration(unit.deterioration, delta)
        if unit.D >= HIGH_URGENCY:
            unit.distress_time += 1
            if unit.E < BASAL_COST:
                unit.distress_unresolved += 1
        if unit.g_mode == "free":
            target = modulation_target(
                unit.deterioration,
                unit.corroboration,
                unit.reliability,
                unit.expected_unc,
                unit.unexpected_unc,
            )
            unit.g = update_g(unit.g, target)
        elif unit.g_mode == "clamped":
            unit.g = unit.g_clamp.copy()
        elif unit.g_mode == "risk_cost":
            unit.g = G_REST.copy()
        else:
            raise ValueError(unit.g_mode)

    def _fold(self, unit: Unit, evidence: Evidence) -> None:
        channel = evidence.channel if evidence.channel is not None else PROBE_CHANNEL.get(evidence.probe, W_CONTACT)
        weighted = Evidence(
            probe=evidence.probe,
            symbol=evidence.symbol,
            weight=float(unit.g[channel]),
            source_id=evidence.source_id,
            sequence_id=evidence.sequence_id,
            channel=channel,
        )
        posterior, flagged, marginal = fold_evidence(unit.posterior, weighted)
        unit.last_marginal = marginal
        if flagged:
            unit.unexplained = True
            return
        if evidence.symbol in ("no_signal", "none", ""):
            return
        unit.posterior = posterior
        unit.trace = blend_trace(unit.trace, unit.posterior, float(unit.g[ETA]))

    def _enqueue_toward(self, origin: int, dest: int, probe: str, symbol: str) -> bool:
        if origin == dest:
            unit = self.units[origin]
            if probe == "request":
                seen = self._symbol_for(unit, "probe_precise")
                self._fold(
                    unit,
                    Evidence(probe="probe_precise", symbol=seen, source_id=origin, channel=W_CONTACT),
                )
            else:
                self._fold(
                    unit,
                    Evidence(probe=probe, symbol=symbol, source_id=origin, channel=PROBE_CHANNEL.get(probe, W_CONTACT)),
                )
            return True
        nxt = next_hop(origin, dest, self.arena.blocked_edges, self.arena.rows, self.arena.cols)
        if nxt is None:
            self.queue.dropped += 1
            return False
        self.queue.enqueue(
            Message(
                origin=origin,
                source=origin,
                dest=dest,
                sequence_id=self.queue.fresh_sequence(),
                send_tick=self.tick,
                delivery_tick=self.tick + 1,
                probe=probe,
                symbol=symbol,
                hop_target=nxt,
            )
        )
        self._charge_comm(origin)
        return True

    def _route(self, message: Message) -> None:
        recipient_id = message.hop_target
        if recipient_id == message.dest:
            key = (message.origin, message.sequence_id)
            unit = self.units[recipient_id]
            if key in unit.seen_evidence:
                return
            unit.seen_evidence.add(key)
            if message.probe == "request" and self.arena.auto_answer_requests:
                self._probe_requests[recipient_id] = message.origin
                return
            self._fold(
                unit,
                Evidence(
                    probe=message.probe,
                    symbol=message.symbol,
                    source_id=message.origin,
                    sequence_id=message.sequence_id,
                    channel=W_MESSAGE,
                ),
            )
            return
        nxt = next_hop(recipient_id, message.dest, self.arena.blocked_edges, self.arena.rows, self.arena.cols)
        if nxt is None or message.ttl_hops <= 1:
            self.queue.dropped += 1
            return
        if not edge_open(recipient_id, nxt, self.arena.blocked_edges):
            self.queue.dropped += 1
            return
        self.queue.enqueue(
            Message(
                origin=message.origin,
                source=recipient_id,
                dest=message.dest,
                sequence_id=message.sequence_id,
                send_tick=self.tick,
                delivery_tick=self.tick + 1,
                probe=message.probe,
                symbol=message.symbol,
                hop_target=nxt,
                ttl_hops=message.ttl_hops - 1,
            )
        )
        self._charge_comm(recipient_id)

    def _charge_comm(self, unit_id: int) -> None:
        unit = self.units[unit_id]
        paid = min(max(0.0, unit.E), RELAY_HANDLING)
        unit.E -= paid
        self.ledger.dissipated += paid
        self.comm_spent += paid

    def _symbol_for(self, unit: Unit, probe: str) -> str:
        forced = None if self.arena.force_symbol is None else self.arena.force_symbol.get((unit.id, probe))
        if forced is not None:
            return forced
        if probe in ("probe_ext", "probe_precise") and unit.cell != self.arena.window_cell:
            return "no_signal"
        if probe == "probe_int" and unit.id != self.arena.actor_id:
            return "no_signal"
        if probe == "move":
            return sample_symbol("move", self.arena.cause_for(self.arena.actor_id), self.rng, self.arena.deterministic_obs)
        return sample_symbol(probe, self.arena.cause_for(self.arena.actor_id), self.rng, self.arena.deterministic_obs)

    def _action_cost(self, unit: Unit, action: str, moved: bool) -> float:
        if action == "move":
            return MOVE_COST
        if action == "step_to":
            return MOVE_COST if moved else 0.0
        if action == "request_remote":
            return float(unit.forecast.remote_cost)
        if action == "probe_both":
            return ACTION_COST["probe_int"] + float(unit.forecast.remote_cost)
        return float(ACTION_COST.get(action, 0.0))

    def _apply_action_effects(self, unit: Unit, action: str) -> str:
        """Side effects beyond the energy debit: motion, probes, draws, requests."""
        if action == "step_to":
            dest = unit.move_toward
            legal = (
                dest is not None
                and dest in neighbors(unit.cell, self.arena.rows, self.arena.cols)
                and edge_open(unit.cell, dest, self.arena.blocked_edges)
                and not any(other.cell == dest and other.id != unit.id for other in self.units)
            )
            if not legal:
                return "move_blocked"
            unit.cell = int(dest)
            return "step_to"
        if action == "draw":
            unit.E, self.ledger.source, _drawn = take_up(unit.E, self.ledger.source, 5.0)
            return "draw"
        if action in ("probe_int", "probe_ext", "probe_precise", "move"):
            probe = "move" if action == "move" else action
            symbol = self._symbol_for(unit, probe)
            if symbol != "no_signal":
                self._fold(unit, Evidence(probe=probe, symbol=symbol, source_id=unit.id, channel=PROBE_CHANNEL[probe]))
            if action in ("probe_ext", "probe_precise") and unit.id == self.arena.sensor_id:
                # The window sensor forwards what it saw. A direct probe_ext is the
                # weak complementary view; probe_precise is the paid remote look.
                if unit.id != self.arena.actor_id and symbol != "no_signal":
                    self._enqueue_toward(unit.id, self.arena.actor_id, probe, symbol)
            return action
        if action == "request_remote":
            self._enqueue_toward(unit.id, self.arena.sensor_id, "request", "ask")
            return action
        if action == "probe_both":
            symbol = self._symbol_for(unit, "probe_int")
            if symbol != "no_signal":
                self._fold(unit, Evidence(probe="probe_int", symbol=symbol, source_id=unit.id, channel=W_INTERO))
            self._enqueue_toward(unit.id, self.arena.sensor_id, "request", "ask")
            return action
        return action

    def step(
        self,
        forced_actions: dict[int, str] | None = None,
        transfer_requests: list[TransferRequest] | None = None,
    ) -> StepRecord:
        forced_actions = dict(forced_actions or {})
        transfer_requests = list(transfer_requests or [])

        # In-flight energy arrives or is refunded before decisions.
        self._settle_flights()

        for message in self.queue.deliver(self.tick):
            self._route(message)

        # A request that arrived this tick is answered this same tick only as
        # a forced probe if the experiment left that unit's action free. The
        # reference episodes force actions explicitly; auto-answer covers the
        # policy's request_remote when the sensor was not given a forced action.
        for sensor_id in list(self._probe_requests):
            if sensor_id not in forced_actions:
                # The paid remote look is the precise probe, not the weak
                # complementary view used when the sensor is told to probe_ext.
                forced_actions[sensor_id] = "probe_precise"
            self._probe_requests.pop(sensor_id, None)

        observations = [self.observe(u) for u in self.units]
        del observations  # recorded on the unit and in provenance

        for unit in self.units:
            self._update_modulation(unit)

        # Stage E hook. Empty in this pass.
        self.workspace.contest([])
        self.workspace_calls += 1
        if self.learning_track is not None and not self.learning_track.ready():
            self.learning_declined = True

        actions: dict[int, str] = {}
        for unit in self.units:
            if unit.id in forced_actions:
                actions[unit.id] = forced_actions[unit.id]
            elif unit.unexplained:
                actions[unit.id] = "diagnose"
            else:
                decision = choose(
                    unit.posterior,
                    unit.E,
                    unit.T,
                    unit.g,
                    unit.forecast,
                    risk_cost_only=(unit.g_mode == "risk_cost"),
                )
                actions[unit.id] = decision.action

        # Lower ids move first. A cell freed by an earlier move can be entered
        # in the same tick; two units cannot claim one destination.
        moved = {u.id: False for u in self.units}
        resolved_actions = dict(actions)
        occupied = {u.id: u.cell for u in self.units}
        for unit in sorted(self.units, key=lambda u: u.id):
            if actions[unit.id] != "step_to":
                continue
            dest = unit.move_toward
            legal = (
                dest is not None
                and dest in neighbors(unit.cell, self.arena.rows, self.arena.cols)
                and edge_open(unit.cell, dest, self.arena.blocked_edges)
                and dest not in occupied.values()
            )
            if not legal:
                resolved_actions[unit.id] = "move_blocked"
                continue
            occupied.pop(unit.id, None)
            occupied[unit.id] = int(dest)
            moved[unit.id] = True

        snapshot = self._energies()
        heats = self._heats()
        committed = np.zeros(len(self.units), dtype=float)
        for unit in self.units:
            spend = BASAL_COST + self._action_cost(unit, resolved_actions[unit.id], moved[unit.id])
            committed[unit.id] = min(spend, float(snapshot[unit.id]))

        self.ledger.last_flow = np.zeros((len(self.units), len(self.units)), dtype=float)
        if self.schedule == "sync":
            _net, accepted, flow = resolve_transfers(
                snapshot, committed, transfer_requests, honored=self.ledger.honored_tids
            )
            self.ledger.last_flow = flow
            self._book_transfers(accepted)
        else:
            order = list(self.async_order) if self.async_order is not None else list(range(len(self.units)))
            if self.async_order is None:
                self.rng.shuffle(order)
            energies = snapshot.copy()
            for src in order:
                mine = [r for r in transfer_requests if r.src == src]
                _net, accepted, part = resolve_transfers(
                    energies, committed, mine, honored=self.ledger.honored_tids
                )
                self.ledger.last_flow = self.ledger.last_flow + part
                self._book_transfers(accepted, mutate_energies=energies)

        # Debit the basal and action costs that transfers were not allowed to touch.
        for unit in self.units:
            spend = float(committed[unit.id])
            paid = min(max(0.0, unit.E), spend)
            unit.E -= paid
            self.ledger.dissipated += paid
            self.ledger.shortfall += spend - paid

        for unit in self.units:
            action = resolved_actions[unit.id]
            if action == "step_to" and moved[unit.id]:
                unit.cell = int(unit.move_toward)  # type: ignore[arg-type]
                continue
            if action == "move_blocked":
                continue
            resolved_actions[unit.id] = self._apply_action_effects(unit, action)

        exchange = heat_exchange_flows(heats, self._heat_pairs())
        for unit in self.units:
            activity = float(committed[unit.id])
            unit.T, bath = step_heat(
                heats[unit.id],
                activity=activity,
                leak=self.arena.heat_leak,
                exchange_in=float(exchange[unit.id]),
            )
            self.ledger.heat_bath += bath

        if any(u.distress_time >= self.distress_cap for u in self.units) and self.arena.heat_leak > 0.0:
            self.arena.heat_leak = 0.0
            self.capped = True

        record = StepRecord(
            tick=self.tick,
            energies=[float(u.E) for u in self.units],
            heats=[float(u.T) for u in self.units],
            urgency=[float(u.D) for u in self.units],
            actions=dict(resolved_actions),
            g=[u.g.copy() for u in self.units],
            posteriors=[u.posterior.copy() for u in self.units],
            distress=[u.distress_time for u in self.units],
            ledger_error=self.conservation_error(),
            transfer_imbalance=antisymmetric_residual(self.ledger.last_flow)
            if self.ledger.last_flow is not None
            else 0.0,
            comm_spent=float(self.comm_spent),
        )
        self.records.append(record)
        self.tick += 1
        return record

    def _heat_pairs(self) -> list[tuple[int, int]]:
        """Pairs of unit indices that currently occupy neighboring cells."""
        by_cell = {unit.cell: index for index, unit in enumerate(self.units)}
        pairs = []
        for index, unit in enumerate(self.units):
            for ncell in neighbors(unit.cell, self.arena.rows, self.arena.cols):
                other = by_cell.get(ncell)
                if other is not None and index < other:
                    pairs.append((index, other))
        return pairs

    def _book_transfers(
        self,
        accepted: list[TransferRequest],
        mutate_energies: np.ndarray | None = None,
    ) -> None:
        """Move immediate transfers now. Delayed ones leave the sender for in_transit."""
        for req in accepted:
            if req.tid in self.ledger.honored_tids:
                continue
            self.ledger.honored_tids.add(req.tid)
            if req.delay <= 0:
                self.units[req.src].E -= req.amount
                self.units[req.dst].E += req.amount
                if mutate_energies is not None:
                    mutate_energies[req.src] -= req.amount
                    mutate_energies[req.dst] += req.amount
                continue
            self.units[req.src].E -= req.amount
            if mutate_energies is not None:
                mutate_energies[req.src] -= req.amount
            self.ledger.in_transit += req.amount
            arrive = self.tick + req.delay
            expiry = self.tick + req.expiry if req.expiry is not None else arrive
            self.ledger.flights.append(
                InFlight(
                    tid=req.tid,
                    src=req.src,
                    dst=req.dst,
                    amount=req.amount,
                    arrive_tick=arrive,
                    expiry_tick=expiry,
                )
            )

    def _settle_flights(self) -> None:
        still: list[InFlight] = []
        for flight in self.ledger.flights:
            if self.tick >= flight.arrive_tick:
                self.units[flight.dst].E += flight.amount
                self.ledger.in_transit -= flight.amount
            elif self.tick >= flight.expiry_tick:
                self.units[flight.src].E += flight.amount
                self.ledger.in_transit -= flight.amount
            else:
                still.append(flight)
        self.ledger.flights = still


def make_single(seed: int = 0, **unit_kwargs) -> Simulator:
    arena = Arena(rows=1, cols=1, window_cell=0, actor_id=0, sensor_id=0, sigma_e=0.0, sigma_t=0.0)
    unit = make_unit(0, cell=0, **unit_kwargs)
    return Simulator([unit], arena, seed=seed)


def make_lattice(seed: int = 0, *, blocked: frozenset[tuple[int, int]] | None = None, energy: float = 50.0) -> Simulator:
    # Idle units have no task reward, so an unforced policy rests instead of
    # spending the reserve on a probe the experiment did not ask for.
    idle = Forecast(task_reward=0.0, wrong_waste=0.0, impending_unresolved_cost=0.0)
    units = [make_unit(i, energy=energy, heat=T_AMBIENT, cell=i, forecast=idle) for i in range(LATTICE_N)]
    arena = Arena(
        blocked_edges=blocked if blocked is not None else frozenset(),
        sigma_e=0.0,
        sigma_t=0.0,
        deterministic_obs=True,
        sensor_id=SENSOR_ID,
        actor_id=ACTOR_ID,
        window_cell=WINDOW_CELL,
    )
    return Simulator(units, arena, seed=seed)


def channel_index(name: str) -> int:
    return CHANNEL_NAMES.index(name)

"""Physical sheet and local-learning primitives for the transmitter experiments."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .transmitter_reserve_study import CAP, CARRY_COST, ESSENTIAL, OPTIONAL, OPTIONAL_VALUE
from .transmitter_study import DIFFUSION, FLOW_LOSS, RELEASE_COST, RETENTION

WINDOW = 32
CUTOVER = 4 * WINDOW
TICKS = 8 * WINDOW
HORIZON = 5
READY = 0.12


@dataclass(frozen=True)
class World:
    inlet: np.ndarray
    load: np.ndarray
    links: np.ndarray
    coords: np.ndarray
    random: np.ndarray
    episode: np.ndarray

    @property
    def n(self) -> int:
        return self.inlet.shape[1]

    @property
    def shortage(self) -> np.ndarray:
        return self.inlet < ESSENTIAL

    @property
    def starts(self) -> np.ndarray:
        return beginnings(self.shortage)

    @property
    def drain_starts(self) -> np.ndarray:
        return beginnings(self.load > OPTIONAL)

    def warning(self, horizon: int = HORIZON, *, drain: bool = False) -> np.ndarray:
        starts = self.drain_starts if drain else self.starts
        answer = np.zeros_like(starts)
        for offset in range(1, horizon + 1):
            answer[:-offset] |= starts[offset:]
        return answer & ~(self.load > OPTIONAL if drain else self.shortage)


def beginnings(active: np.ndarray) -> np.ndarray:
    return active & ~np.vstack((np.zeros_like(active[:1]), active[:-1]))


def make_world(seed: int, *, shape: tuple[int, int] = (4, 6), reverse: bool = False,
               mixed: bool = False, moving: bool = False, spread: float = 0.60,
               unseen: bool = False) -> World:
    rng = np.random.default_rng(seed)
    coords = np.indices(shape).reshape(2, -1).T
    n = len(coords)
    inlet = rng.uniform(0.47, 0.51, (TICKS, n))
    load = np.full_like(inlet, OPTIONAL)
    distances = abs(coords[:, None] - coords).sum(axis=2)
    contacts = distances == 1
    links = np.broadcast_to(contacts, (TICKS, n, n)).copy()
    episodes = []
    for slot in range(TICKS // WINDOW):
        axis = int(unseen and slot >= 4)
        scale = shape[axis]
        direction = 0 if not ((reverse and slot >= 4) or (moving and slot >= 6)) else scale - 1
        distance = abs(coords[:, axis] - direction)
        start = slot * WINDOW + int(rng.integers(3, 7))
        pace = int(rng.integers(3, 5))
        wide = bool(rng.random() < spread)
        drain = mixed and slot % 2 != 0
        duration = int(rng.integers(5, 8))
        episodes.append((start, int(wide), int(drain), axis))
        for node, hops in enumerate(distance):
            if hops == 0 or wide:
                onset = start + hops * pace
                if drain:
                    load[onset:onset + duration, node] = OPTIONAL * 1.6
                else:
                    inlet[onset:onset + duration, node] *= 0.11
        if unseen and slot >= 4:
            # A simultaneous independent local disturbance and a changed cut.
            node = int(rng.integers(n))
            inlet[start + 1:start + 6, node] *= 0.15
    for period in (1, 2):
        axis = int(unseen and period == 2)
        seam = min(period, shape[axis] - 2)
        pairs = np.argwhere(np.triu(contacts) & (coords[:, axis, None] == seam)
                            & (coords[:, axis][None, :] == seam + 1))
        if len(pairs):
            for a, b in pairs[rng.choice(len(pairs), size=min(2, len(pairs)), replace=False)]:
                tick = 2 * WINDOW if period == 1 else CUTOVER
                links[tick:, a, b] = links[tick:, b, a] = False
    return World(inlet, load, links, coords, rng.random((TICKS, n)), np.array(episodes))


def isolate(world: World, start: int, stop: int, *, axis: int = 1) -> World:
    links = world.links.copy()
    region = world.coords[:, axis] < np.median(world.coords[:, axis])
    links[start:stop] &= region[:, None] == region
    return replace(world, links=links)


def noise_field(world: World, mode: str, strength: float) -> tuple[np.ndarray, np.ndarray]:
    values = world.random
    zeros = np.zeros_like(values)
    keep = np.ones_like(values)
    if mode == "drop":
        keep = (values >= strength).astype(float)
    elif mode == "extra":
        zeros = 0.3 * (values < strength)
    elif mode == "background":
        zeros += 0.3 * strength
    elif mode == "burst":
        zeros = np.broadcast_to(0.3 * (values[:, :1] < strength), values.shape).copy()
    elif mode != "clean":
        raise ValueError(mode)
    return zeros, keep


def transport(field: np.ndarray, links: np.ndarray) -> np.ndarray:
    degrees = links.sum(axis=1)
    share = DIFFUSION / np.maximum(degrees, 1)
    return RETENTION * ((1.0 - share * degrees) * field + links @ (share * field))


def signal_cues(world: World, mode: str = "clean", strength: float = 0.0,
                *, encoding: str = "single") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    noise, keep = noise_field(world, mode, strength)
    first, second = world.starts, world.drain_starts
    releases = 0.55 * (first.astype(float) + second)
    a = np.zeros(world.n)
    b = a.copy()
    main, other = np.zeros_like(world.inlet), np.zeros_like(world.inlet)
    for t, links in enumerate(world.links):
        a = transport(a, links) + noise[t]
        b = transport(b, links)
        main[t], other[t] = a / (0.10 + a), b / (0.10 + b)
        if encoding == "separate":
            a += 0.55 * first[t] * keep[t]
            b += 0.55 * second[t] * keep[t]
        elif encoding == "timing":
            # Same total amount per event. Drain release divides across two ticks.
            a += 0.55 * first[t] * keep[t] + 0.275 * second[t] * keep[t]
            if t:
                a += 0.275 * second[t - 1] * keep[t]
        else:
            a += releases[t] * keep[t]
    if encoding == "timing":
        releases = 0.55 * first + 0.275 * second
        releases[1:] += 0.275 * second[:-1]
    return main, other, releases * RELEASE_COST


def fit_receivers(world: World, features: np.ndarray, *, rule: str = "logistic",
                  carry: str = "freeze", drain: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Update only from labels whose whole future window has already elapsed."""
    target = world.warning(drain=drain)
    eligible = ~(world.load > OPTIONAL if drain else world.shortage)
    n, dimensions = features.shape[1:]
    initial = -2.0
    bias = np.full(n, initial)
    weights = np.zeros((n, dimensions))
    base_count, base_total = np.ones(n), np.full(n, 8.0)
    conditional_count = np.ones((4, n))
    conditional_total = np.full((4, n), 8.0)
    output = np.zeros_like(world.inlet)
    identity = np.arange(n)
    bins = np.minimum(3, np.maximum(0, (features[:, :, 0] * 4).astype(int)))
    for t, x in enumerate(features):
        if t == CUTOVER and carry == "reset":
            bias[:] = initial
            weights[:] = 0.0
            base_count[:], base_total[:] = 1.0, 8.0
            conditional_count[:], conditional_total[:] = 1.0, 8.0
        past = t - HORIZON
        can_update = past >= 0 and (t < CUTOVER or carry in {"online", "reset"})
        if can_update and not (carry == "reset" and past < CUTOVER <= t):
            valid = eligible[past]
            if rule == "rate":
                labels = target[past] * valid
                base_count += labels
                base_total += valid
                conditional_count[bins[past], identity] += labels
                conditional_total[bins[past], identity] += valid
            else:
                old = features[past]
                estimate = sigmoid(bias + (weights * old).sum(axis=1))
                error = valid * (target[past] - estimate)
                bias += 0.24 * error
                weights = np.clip(weights + 0.55 * error[:, None] * old, -6.0, 6.0)
        if rule == "rate":
            base = base_count / base_total
            counts = conditional_total[bins[t], identity] - 8.0
            observed = conditional_count[bins[t], identity] - 1.0
            output[t] = (observed + 12.0 * base) / (counts + 12.0)
        else:
            output[t] = sigmoid(bias + (weights * x).sum(axis=1))
    effect = np.std(output[CUTOVER:], axis=0)
    return output, effect


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12, 12)))


def features_for(cue: np.ndarray, temporal: bool = False) -> np.ndarray:
    if not temporal:
        return cue[..., None]
    previous = np.vstack((np.zeros_like(cue[:1]), cue[:-1]))
    prior = np.vstack((np.zeros_like(cue[:2]), cue[:-2]))
    return np.stack((cue, cue - previous, (cue + previous + prior) / 3.0), axis=-1)


@dataclass
class Outcome:
    score: float
    essential: float
    optional: float
    carrying: float
    signaling: float
    false: int
    hits: int
    error: float
    stock: np.ndarray
    service: np.ndarray
    actions: np.ndarray


def simulate(world: World, cue: np.ndarray, *, threshold: float = 1.1, reserve: float = READY,
             carrying: float = CARRY_COST, optional_value: float = OPTIONAL_VALUE,
             charge: np.ndarray | None = None, drain_cue: np.ndarray | None = None,
             action: str = "threshold", killed: np.ndarray | None = None,
             initial: float | np.ndarray = 0.45,
             commitment: tuple[int, int, int, float] | None = None) -> Outcome:
    """Run simultaneous resource flows with paid sensing and no implicit fuel."""
    costs = np.zeros_like(world.inlet) if charge is None else charge
    alive = np.ones_like(world.inlet, dtype=bool) if killed is None else ~killed
    stock = np.broadcast_to(initial, (world.n,)).copy().astype(float)
    total_in = float(stock.sum())
    spent = 0.0
    entering = 0.0
    storage, served, optional, paid, carried = (np.zeros_like(world.inlet) for _ in range(5))
    actions = np.zeros_like(alive)
    shortage = world.shortage
    for t in range(TICKS):
        if t == CUTOVER:
            entering = float(stock.sum())
        spent += float(stock[~alive[t]].sum())
        stock[~alive[t]] = 0
        incoming = world.inlet[t] * alive[t]
        total_in += float(incoming.sum())
        stock += incoming
        paid[t] = np.minimum(stock, costs[t]) * alive[t]
        stock -= paid[t]
        edges = world.links[t] & alive[t, :, None] & alive[t]
        degree = edges.sum(axis=1)
        rate = np.minimum(0.06, 0.5 / np.maximum(degree, 1))
        flow = edges * rate[:, None] * np.maximum(stock[:, None] - stock[None, :], 0.0)
        stock += (1 - FLOW_LOSS) * flow.sum(axis=0) - flow.sum(axis=1)
        spent += FLOW_LOSS * float(flow.sum())
        if commitment is not None and t == commitment[0]:
            _, source, recipient, amount = commitment
            if edges[source, recipient]:
                sent = min(stock[source], amount)
                stock[source] -= sent
                stock[recipient] += (1 - FLOW_LOSS) * sent
                spent += FLOW_LOSS * sent
        served[t] = np.minimum(stock, ESSENTIAL) * alive[t]
        stock -= served[t]
        available = np.minimum(world.load[t], np.maximum(stock - reserve, 0.0))
        if action == "value":
            marginal = np.minimum(available, CAP - np.minimum(stock, CAP))
            # The next unit of stored fuel is worth one unit of essential
            # service during shortage. Local opportunity and leakage set price.
            price = optional_value * available + carrying * np.maximum(stock, READY)
            choose = (cue[t] * np.maximum(0.0, marginal) * (1 - carrying) ** 2) > threshold * price
        else:
            choose = cue[t] >= threshold
        actions[t] = choose & ~shortage[t] & alive[t]
        goal = np.where(actions[t] | shortage[t], CAP, reserve)
        if drain_cue is not None:
            # A second actuator sheds discretionary overhead during a drain.
            # The physical loss occurs only if the service is left enabled.
            waste = np.minimum(stock, np.maximum(world.load[t] - OPTIONAL, 0.0))
            waste *= (drain_cue[t] < threshold) & alive[t]
            stock -= waste
            spent += float(waste.sum())
        optional[t] = np.minimum(OPTIONAL, np.maximum(stock - goal, 0.0)) * alive[t]
        stock -= optional[t]
        carried[t] = carrying * stock
        stock -= carried[t]
        spent += float(np.maximum(stock - CAP, 0.0).sum())
        stock = np.minimum(stock, CAP)
        storage[t] = stock
    test = slice(CUTOVER, None)
    score = served[test].sum() + optional_value * (optional[test].sum() + stock.sum() - entering)
    error = abs(total_in - spent - stock.sum() - sum(x.sum() for x in (served, optional, paid, carried)))
    warning = world.warning()
    return Outcome(float(score), float(served[test].sum()), float(optional[test].sum()),
                   float(carried[test].sum()), float(paid[test].sum()),
                   int((actions[test] & ~warning[test]).sum()), int((actions[test] & warning[test]).sum()),
                   float(error), storage, served, actions)

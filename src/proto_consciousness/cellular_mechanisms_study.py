"""Cellular mechanism studies grounded in docs/brain-cell-atlas.html.

Evaluates four conserved-fuel, local-rule mechanisms on top of transmitter_reserve_study.py:
  1. Linear shunting E/I (PVALB/SST) + spatial concordance gating (VIP)
  2. Activity-dependent 1-hop orthodromic myelination (oligodendrocytes) on 24- and 48-cell sheets
  3. Tiled 2x2 astrocyte/neurovascular depot with 2-tick hemodynamic lag & vasoactive coupling
  4. Presynaptic eligibility-gated (bin > 0) metabotropic plasticity (eta) on reversal & unseen geometry
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
from random import Random
from statistics import mean

import numpy as np

from .adaptive_relay import Network
from .split_evidence_study import cluster_interval
from .transmitter_reserve_study import (
    CAP,
    CARRY_COST,
    EPISODES,
    EVALUATE,
    HORIZON,
    OPTIONAL,
    OPTIONAL_VALUE,
    SLOT,
    TICKS,
    Environment,
    Setting,
    calculate_cues,
    make_environment,
)
from .transmitter_study import DIFFUSION, ESSENTIAL, FLOW_LOSS, RELEASE_COST, RETENTION, SIZE, WIDTH

PROFILES = ("clean", "noisy", "reversed", "background", "extra", "burst")

# Conserved metabolic costs & physiological constants.
EDGE_MYELIN_UPKEEP = 0.00022
META_RELEASE_COST = 0.004
GLIAL_INLET_SHARE = 0.25
GLIAL_CARRY_COST = 0.015
GLIAL_FLOW_LOSS = 0.025
GLIAL_LAG = 2
GLIAL_MAX_DELIVERY = 0.28
VASO_CUE_COST = 0.002


@dataclass(frozen=True)
class CircuitTrace:
    drive: np.ndarray
    upkeep: np.ndarray


def make_extended_environment(seed: int, profile: str) -> Environment:
    """Reuse transmitter_reserve_study worlds and add matched-amplitude noise regimes."""
    base_profile = profile if profile in ("clean", "noisy", "reversed") else "clean"
    env = make_environment(seed, base_profile)
    if profile in ("clean", "noisy", "reversed"):
        return env

    mean_amp = 0.035
    rng = np.random.default_rng(seed + 9001)
    if profile == "background":
        noise = np.full_like(env.inlet, mean_amp)
    elif profile == "extra":
        p = 0.05
        noise = (rng.random(env.inlet.shape) < p) * (mean_amp / p)
    elif profile == "burst":
        p = 0.0125
        starts = rng.random(env.inlet.shape) < p
        burst = starts.astype(float)
        burst[1:] += starts[:-1].astype(float)
        noise = burst * (mean_amp / (2.0 * p))
    else:
        raise ValueError(f"Unknown profile: {profile}")
    return Environment(
        env.inlet, env.starts, env.shortage, env.warning, env.contacts, noise, env.releases
    )


def make_large_environment(seed: int, profile: str, width: int = 12, height: int = 4) -> Environment:
    """12x4 = 48-cell sheet with fast front (pace=2) across all 6 noise profiles."""
    size = width * height
    rng = Random(seed)
    direction = rng.choice((-1, 1))
    inlet = np.array([[rng.uniform(0.47, 0.51) for _ in range(size)] for _ in range(TICKS)])

    horizontal = {(i, i + 1) for i in range(size) if i % width < width - 1}
    vertical = {(i, i + width) for i in range(size - width)}
    graph = Network(size, horizontal | vertical)
    contacts = np.zeros((2, size, size))
    for phase, seam in enumerate(rng.sample(range(2, width - 3), 2)):
        candidates = [
            link for link in sorted(graph.links) if link[0] % width == seam and link[1] - link[0] == 1
        ]
        for link in rng.sample(candidates, 2):
            graph.remove(*link)
        for a, b in graph.links:
            contacts[phase, a, b] = contacts[phase, b, a] = 1.0

    for episode in range(EPISODES):
        start = episode * SLOT + rng.randrange(2, 5)
        pace = 2
        duration = rng.choice((6, 7))
        cur_dir = -direction if profile == "reversed" and episode * SLOT >= EVALUATE else direction
        boundary = 0 if cur_dir == 1 else width - 1
        crosses = rng.random() < 0.55
        for node in range(size):
            step = abs(node % width - boundary)
            if crosses or step == 0:
                onset = start + pace * step
                if onset < TICKS:
                    inlet[onset : min(onset + duration, TICKS), node] *= 0.11

    shortage = inlet < ESSENTIAL
    starts = shortage & ~np.concatenate((np.zeros((1, size), dtype=bool), shortage[:-1]))
    warning = np.zeros_like(starts)
    for offset in range(1, HORIZON + 1):
        warning[:-offset] |= starts[offset:]
    warning &= ~shortage

    mean_amp = 0.035
    nrng = np.random.default_rng(seed + 9001)
    if profile in ("clean", "reversed"):
        noise = np.zeros_like(inlet)
    elif profile == "noisy":
        noise = (nrng.random(inlet.shape) < 0.045) * nrng.uniform(0.04, 0.23, inlet.shape)
    elif profile == "background":
        noise = np.full_like(inlet, mean_amp)
    elif profile == "extra":
        p = 0.05
        noise = (nrng.random(inlet.shape) < p) * (mean_amp / p)
    elif profile == "burst":
        p = 0.0125
        st = nrng.random(inlet.shape) < p
        b = st.astype(float)
        b[1:] += st[:-1].astype(float)
        noise = b * (mean_amp / (2.0 * p))
    else:
        raise ValueError(f"Unknown profile: {profile}")

    releases = 0.55 * starts
    return Environment(inlet, starts, shortage, warning, contacts, noise, releases)


def make_unseen_geometry_environment(seed: int) -> Environment:
    """Train on 6x4 left-to-right; evaluate on unseen 8x3 reversed + simultaneous compound shock."""
    rng = Random(seed + 777)
    size = 24
    inlet = np.array([[rng.uniform(0.47, 0.51) for _ in range(size)] for _ in range(TICKS)])
    contacts = np.zeros((2, size, size))
    for phase, (w, h, seam) in enumerate(((6, 4, 2), (8, 3, 4))):
        horiz = {(i, i + 1) for i in range(size) if i % w < w - 1}
        vert = {(i, i + w) for i in range(size - w)}
        g = Network(size, horiz | vert)
        cands = [e for e in sorted(g.links) if e[0] % w == seam and e[1] - e[0] == 1]
        for e in rng.sample(cands, min(2, len(cands))):
            g.remove(*e)
        for a, b in g.links:
            contacts[phase, a, b] = contacts[phase, b, a] = 1.0

    for ep in range(EPISODES):
        start = ep * SLOT + rng.randrange(3, 6)
        pace = 3
        dur = 6
        if ep * SLOT < EVALUATE:
            crosses = rng.random() < 0.60
            for node in range(size):
                step = node % 6
                if crosses or step == 0:
                    onset = start + pace * step
                    inlet[onset : min(onset + dur, TICKS), node] *= 0.11
        else:
            crosses = rng.random() < 0.60
            compound = rng.random() < 0.40
            for node in range(size):
                x = node % 8
                step_r = 7 - x
                if crosses or step_r == 0:
                    onset = start + pace * step_r
                    if onset < TICKS:
                        inlet[onset : min(onset + dur, TICKS), node] *= 0.11
                if compound and x <= 2:
                    onset2 = start + 2 + pace * x
                    if onset2 < TICKS:
                        inlet[onset2 : min(onset2 + 5, TICKS), node] *= 0.15

    shortage = inlet < ESSENTIAL
    starts = shortage & ~np.concatenate((np.zeros((1, size), dtype=bool), shortage[:-1]))
    warning = np.zeros_like(starts)
    for offset in range(1, HORIZON + 1):
        warning[:-offset] |= starts[offset:]
    warning &= ~shortage
    nrng = np.random.default_rng(seed + 888)
    noise = (nrng.random(inlet.shape) < 0.03) * nrng.uniform(0.03, 0.16, inlet.shape)
    releases = 0.55 * starts
    return Environment(inlet, starts, shortage, warning, contacts, noise, releases)


def rate_learner_forecasts(world: Environment, cue: np.ndarray) -> np.ndarray:
    """Local binned empirical rate learner trained strictly on delayed outcomes for tick < EVALUATE."""
    size = world.inlet.shape[1]
    edges = np.array([0.05, 0.15, 0.30, 0.50, 0.70])
    n_bins = len(edges) + 1
    pos = np.full((size, n_bins), 1.0)
    tot = np.full((size, n_bins), 8.0)
    probs = np.zeros_like(cue)
    bins = np.digitize(cue, edges)

    for tick in range(EVALUATE):
        probs[tick] = pos[np.arange(size), bins[tick]] / tot[np.arange(size), bins[tick]]
        if tick >= HORIZON:
            pt = tick - HORIZON
            occurred = world.starts[pt + 1 : tick + 1].any(axis=0)
            eligible = ~world.shortage[pt]
            b = bins[pt]
            idx = np.arange(size)[eligible]
            pos[idx, b[eligible]] += occurred[eligible].astype(float)
            tot[idx, b[eligible]] += 1.0

    for tick in range(EVALUATE, TICKS):
        probs[tick] = pos[np.arange(size), bins[tick]] / tot[np.arange(size), bins[tick]]
    return probs


def simulate_ei_myelin(
    world: Environment,
    *,
    mode: str = "adaptive_1hop",  # "diffusive", "uniform_1hop", "adaptive_1hop", "yoked_random_1hop"
    use_shunt: bool = True,
    use_disinhibit: bool = True,
    seed: int = 0,
) -> CircuitTrace:
    """Linear shunting E/I + spatial concordance gating + activity-dependent 1-hop myelination."""
    size = world.inlet.shape[1]
    ligand = np.zeros(size)
    inhib = np.zeros(size)
    axon_arrival = np.zeros(size)

    m1 = world.contacts[0].copy() if mode == "uniform_1hop" else np.zeros((size, size), dtype=float)
    elig1 = np.zeros((size, size), dtype=float)

    drive = np.zeros_like(world.inlet)
    upkeep_hist = np.zeros_like(world.inlet)

    eff_low = RETENTION * DIFFUSION
    eff_high = 0.85
    rng = np.random.default_rng(seed + 555)

    for tick in range(TICKS):
        phase = int(tick >= EVALUATE)
        contacts = world.contacts[phase]
        m1 *= contacts

        degrees = contacts.sum(axis=1)
        divisors = np.maximum(degrees, 1.0)
        retained = np.where(degrees > 0.0, 1.0 - DIFFUSION, 1.0)

        ligand = RETENTION * (retained * ligand + DIFFUSION * (contacts @ (ligand / divisors)))
        ligand += axon_arrival
        axon_arrival.fill(0.0)
        ligand += world.noise[tick]

        if mode in ("uniform_1hop", "adaptive_1hop", "yoked_random_1hop"):
            upkeep_hist[tick] = EDGE_MYELIN_UPKEEP * m1.sum(axis=1)

        nbr_mean = contacts @ (ligand / divisors)
        nbr_active = contacts @ (ligand > 0.025).astype(float)

        if use_shunt:
            net_exc = np.maximum(ligand - 0.85 * inhib, 0.0)
            raw_drive = net_exc / (0.10 + ligand + 2.2 * inhib)
            if use_disinhibit:
                corroborated = (nbr_active >= 2.0) & (ligand <= 3.5 * np.maximum(nbr_mean, 0.01))
                drive[tick] = np.where(corroborated, raw_drive, 0.0)
            else:
                drive[tick] = raw_drive
        else:
            drive[tick] = ligand / (0.10 + ligand)

        inhib = 0.55 * inhib + 0.65 * ligand + 0.45 * nbr_mean

        if tick < EVALUATE:
            elig1 *= 0.72
            st = world.starts[tick].astype(float)
            if mode == "adaptive_1hop":
                m1 = np.clip(m1 * 0.996 + 0.55 * elig1 * st[None, :], 0.0, 1.0) * contacts
            elif mode == "yoked_random_1hop" and st.any():
                rand_e = rng.random((size, size)) * contacts
                scale = float((elig1 * st[None, :]).sum()) / max(float(rand_e.sum()), 1e-9)
                m1 = np.clip(m1 * 0.996 + 0.55 * rand_e * scale, 0.0, 1.0) * contacts

        rel = world.releases[tick]
        if mode == "diffusive":
            ligand += rel
        else:
            non_stressed = (~world.shortage[tick]).astype(float)
            targets_1 = contacts * non_stressed[None, :]
            deg_1 = targets_1.sum(axis=1)
            elig1 = np.maximum(elig1, (rel > 0).astype(float)[:, None] * targets_1)
            e1 = eff_low + m1 * (eff_high - eff_low)
            send_1 = np.where(deg_1 > 0, rel / np.maximum(deg_1, 1.0), 0.0)
            axon_arrival += (targets_1 * e1).T @ send_1
            ligand += np.where(deg_1 == 0, rel, 0.0)

    return CircuitTrace(drive=drive, upkeep=upkeep_hist)


def simulate_eligibility_eta(
    world: Environment,
    *,
    eligibility_gate: bool = True,
    online_eta: bool = True,
    shift_meta: bool = False,
    seed: int = 0,
) -> tuple[CircuitTrace, np.ndarray, np.ndarray, np.ndarray]:
    """Presynaptic eligibility-gated (bin > 0) metabotropic plasticity on adaptive_1hop E/I drive."""
    size = world.inlet.shape[1]
    fast_tr = simulate_ei_myelin(world, mode="adaptive_1hop", seed=seed)

    meta = np.zeros(size)
    meta_hist = np.zeros_like(world.inlet)
    meta_cost = np.zeros_like(world.inlet)
    for tick in range(TICKS):
        contacts = world.contacts[int(tick >= EVALUATE)]
        deg = contacts.sum(axis=1)
        div = np.maximum(deg, 1.0)
        ret = np.where(deg > 0.0, 0.55, 1.0)
        meta = 0.86 * (ret * meta + 0.45 * (contacts @ (meta / div)))
        meta_hist[tick] = meta / (0.15 + meta)
        m_rel = 0.25 * world.starts[tick].astype(float)
        meta += m_rel
        meta_cost[tick] = m_rel * META_RELEASE_COST

    if shift_meta:
        meta_hist[EVALUATE:] = np.roll(meta_hist[EVALUATE:], SLOT + 11, axis=0)

    edges = np.array([0.05, 0.15, 0.30, 0.50, 0.70])
    n_bins = len(edges) + 1
    pos = np.full((size, n_bins), 1.0)
    tot = np.full((size, n_bins), 8.0)
    probs = np.zeros_like(fast_tr.drive)
    bins = np.digitize(fast_tr.drive, edges)

    for tick in range(TICKS):
        probs[tick] = pos[np.arange(size), bins[tick]] / tot[np.arange(size), bins[tick]]
        if tick >= HORIZON and (tick < EVALUATE or online_eta):
            pt = tick - HORIZON
            occurred = world.starts[pt + 1 : tick + 1].any(axis=0)
            b = bins[pt]
            eligible = ~world.shortage[pt]
            if tick < EVALUATE:
                idx = np.arange(size)[eligible]
                pos[idx, b[eligible]] += occurred[eligible].astype(float)
                tot[idx, b[eligible]] += 1.0
            else:
                if eligibility_gate:
                    eligible = eligible & (b > 0)
                if eligible.any():
                    surprise = np.abs(occurred.astype(float) - probs[pt])
                    eta = np.where((surprise > 0.25) & (meta_hist[tick] > 0.08), 0.30, 0.0)
                    idx = np.arange(size)[eligible]
                    e_sub = eta[eligible]
                    pos[idx, b[eligible]] = (1.0 - e_sub) * pos[idx, b[eligible]] + e_sub * (
                        6.0 * occurred[eligible].astype(float)
                    )
                    tot[idx, b[eligible]] = (1.0 - e_sub) * tot[idx, b[eligible]] + e_sub * 6.0

    return fast_tr, probs, meta_cost, pos[:, 0].copy()


def build_tile_map(width: int, height: int) -> tuple[np.ndarray, int]:
    """Map each cell in a width x height sheet to a non-overlapping 2x2 astrocyte/vascular tile."""
    size = width * height
    tw = width // 2
    tile_of = np.zeros(size, dtype=int)
    for idx in range(size):
        x, y = idx % width, idx // width
        tile_of[idx] = (y // 2) * tw + (x // 2)
    return tile_of, (width // 2) * (height // 2)


def run_conserved_trial(
    world: Environment,
    arm: str,
    setting: Setting,
    trace: CircuitTrace,
    *,
    extra_cost: np.ndarray | None = None,
    carrying_cost: float = CARRY_COST,
) -> dict:
    """Conserved-fuel simulation supporting arbitrary sheet size, myelin upkeep, and peptide cost."""
    size = world.inlet.shape[1]
    if arm == "local":
        requested = np.zeros_like(world.shortage, dtype=bool)
    elif arm == "oracle":
        requested = world.warning & ~world.shortage
    else:
        requested = (trace.drive >= setting.threshold) & ~world.shortage

    reserve_target = np.where(requested | world.shortage, CAP, setting.reserve)
    stock = np.full(size, 0.45)
    essential = optional = carrying = forwarding = spent_rel = spent_upk = spent_ext = overflow = 0.0
    eval_ess = eval_opt = eval_upk = eval_ext = 0.0
    stock_at_eval = 0.0
    release_cost = (
        world.releases * RELEASE_COST if arm not in ("local", "oracle") else np.zeros_like(world.inlet)
    )
    ext = np.zeros_like(world.inlet) if extra_cost is None else extra_cost

    for tick in range(TICKS):
        if tick == EVALUATE:
            stock_at_eval = float(stock.sum())
        stock += world.inlet[tick] - release_cost[tick]
        p_upk = np.minimum(trace.upkeep[tick], np.maximum(stock, 0.0))
        stock -= p_upk
        p_ext = np.minimum(ext[tick], np.maximum(stock, 0.0))
        stock -= p_ext

        contacts = world.contacts[int(tick >= EVALUATE)]
        flow = contacts * 0.06 * np.maximum(stock[:, None] - stock[None, :], 0.0)
        stock += (1.0 - FLOW_LOSS) * flow.sum(axis=0) - flow.sum(axis=1)
        served = np.minimum(ESSENTIAL, stock)
        stock -= served
        work = np.minimum(OPTIONAL, np.maximum(stock - reserve_target[tick], 0.0))
        stock -= work
        leaked = carrying_cost * stock
        stock -= leaked

        essential += float(served.sum())
        optional += float(work.sum())
        carrying += float(leaked.sum())
        forwarding += FLOW_LOSS * float(flow.sum())
        spent_rel += float(release_cost[tick].sum())
        spent_upk += float(p_upk.sum())
        spent_ext += float(p_ext.sum())
        overflow += float(np.maximum(stock - CAP, 0.0).sum())
        stock = np.minimum(stock, CAP)

        if tick >= EVALUATE:
            eval_ess += float(served.sum())
            eval_opt += float(work.sum())
            eval_upk += float(p_upk.sum())
            eval_ext += float(p_ext.sum())

    final = float(stock.sum())
    error = abs(
        world.inlet.sum()
        + 0.45 * size
        - final
        - (essential + optional + carrying + forwarding + spent_rel + spent_upk + spent_ext + overflow)
    )
    assess = slice(EVALUATE, None)
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final - stock_at_eval),
        "essential": eval_ess,
        "upkeep": eval_upk,
        "meta_cost": eval_ext,
        "timely_warnings": int((requested[assess] & world.warning[assess]).sum()),
        "false_alarms": int((requested[assess] & ~world.warning[assess]).sum()),
        "ledger_error": float(error),
    }


def run_neurovascular_trial(
    world: Environment,
    arm: str,
    setting: Setting,
    trace: CircuitTrace,
    *,
    width: int = 12,
    height: int = 4,
    use_glia: bool = True,
    use_coupling: bool = True,
    shift_coupling: bool = False,
) -> dict:
    """Conserved-fuel simulation with 2x2 astrocyte/vascular tiles and 2-tick hemodynamic lag."""
    size = world.inlet.shape[1]
    if not use_glia:
        res = run_conserved_trial(world, arm, setting, trace)
        res["glial_delivered"] = 0.0
        return res

    tile_of, n_tiles = build_tile_map(width, height)
    tile_cap = 4.0 * CAP * 0.55

    if arm == "local":
        requested = np.zeros_like(world.shortage, dtype=bool)
    elif arm == "oracle":
        requested = world.warning & ~world.shortage
    else:
        requested = (trace.drive >= setting.threshold) & ~world.shortage

    vaso_signal = requested.copy() if use_coupling else np.zeros_like(world.shortage, dtype=bool)
    if shift_coupling:
        vaso_signal[EVALUATE:] = np.roll(vaso_signal[EVALUATE:], SLOT + 11, axis=0)

    reserve_target = np.where(requested | world.shortage, CAP, setting.reserve)
    cell_stock = np.full(size, 0.45 * (1.0 - GLIAL_INLET_SHARE))
    glial_stock = np.zeros(n_tiles)
    for i in range(size):
        glial_stock[tile_of[i]] += 0.45 * GLIAL_INLET_SHARE

    in_flight: deque[np.ndarray] = deque(np.zeros(size) for _ in range(GLIAL_LAG))
    essential = optional = cell_carry = glial_carry = forwarding = glial_loss = 0.0
    spent_rel = spent_upk = spent_vaso = cell_over = 0.0
    eval_ess = eval_opt = eval_upk = eval_deliv = 0.0
    stock_at_eval = 0.0
    release_cost = (
        world.releases * RELEASE_COST if arm not in ("local", "oracle") else np.zeros_like(world.inlet)
    )

    for tick in range(TICKS):
        if tick == EVALUATE:
            stock_at_eval = float(
                cell_stock.sum() + glial_stock.sum() + sum(float(a.sum()) for a in in_flight)
            )

        arriving = in_flight.popleft()
        cell_stock += arriving
        if tick >= EVALUATE:
            eval_deliv += float(arriving.sum())

        # Route up to GLIAL_INLET_SHARE into tile depot until tile_cap; excess flows straight to cells.
        cell_in = world.inlet[tick] * (1.0 - GLIAL_INLET_SHARE)
        glial_want = world.inlet[tick] * GLIAL_INLET_SHARE
        for t_id in range(n_tiles):
            members = np.where(tile_of == t_id)[0]
            w_sum = float(glial_want[members].sum())
            room = max(tile_cap - glial_stock[t_id], 0.0)
            taken = min(w_sum, room)
            glial_stock[t_id] += taken
            if w_sum > 0.0 and taken < w_sum:
                cell_in[members] += glial_want[members] * (1.0 - taken / w_sum)

        cell_stock += cell_in - release_cost[tick]
        p_upk = np.minimum(trace.upkeep[tick], np.maximum(cell_stock, 0.0))
        cell_stock -= p_upk
        p_vaso = np.minimum(np.where(vaso_signal[tick], VASO_CUE_COST, 0.0), np.maximum(cell_stock, 0.0))
        cell_stock -= p_vaso

        want = np.where(world.shortage[tick] | vaso_signal[tick], GLIAL_MAX_DELIVERY, 0.0)
        dispatched_gross = np.zeros(size)
        for t_id in range(n_tiles):
            members = np.where(tile_of == t_id)[0]
            d_sum = float(want[members].sum())
            if d_sum > 0.0 and glial_stock[t_id] > 0.0:
                scale = min(1.0, glial_stock[t_id] / d_sum)
                take = want[members] * scale
                dispatched_gross[members] = take
                glial_stock[t_id] -= float(take.sum())
        loss = GLIAL_FLOW_LOSS * dispatched_gross
        in_flight.append(dispatched_gross - loss)
        glial_loss += float(loss.sum())

        contacts = world.contacts[int(tick >= EVALUATE)]
        flow = contacts * 0.06 * np.maximum(cell_stock[:, None] - cell_stock[None, :], 0.0)
        cell_stock += (1.0 - FLOW_LOSS) * flow.sum(axis=0) - flow.sum(axis=1)
        served = np.minimum(ESSENTIAL, cell_stock)
        cell_stock -= served
        work = np.minimum(OPTIONAL, np.maximum(cell_stock - reserve_target[tick], 0.0))
        cell_stock -= work

        c_leak = CARRY_COST * cell_stock
        cell_stock -= c_leak
        g_leak = GLIAL_CARRY_COST * glial_stock
        glial_stock -= g_leak

        essential += float(served.sum())
        optional += float(work.sum())
        cell_carry += float(c_leak.sum())
        glial_carry += float(g_leak.sum())
        forwarding += FLOW_LOSS * float(flow.sum())
        spent_rel += float(release_cost[tick].sum())
        spent_upk += float(p_upk.sum())
        spent_vaso += float(p_vaso.sum())
        cell_over += float(np.maximum(cell_stock - CAP, 0.0).sum())
        cell_stock = np.minimum(cell_stock, CAP)

        if tick >= EVALUATE:
            eval_ess += float(served.sum())
            eval_opt += float(work.sum())
            eval_upk += float(p_upk.sum())

    final_total = float(
        cell_stock.sum() + glial_stock.sum() + sum(float(a.sum()) for a in in_flight)
    )
    error = abs(
        world.inlet.sum()
        + 0.45 * size
        - final_total
        - (
            essential
            + optional
            + cell_carry
            + glial_carry
            + forwarding
            + glial_loss
            + spent_rel
            + spent_upk
            + spent_vaso
            + cell_over
        )
    )
    assess = slice(EVALUATE, None)
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "upkeep": eval_upk,
        "meta_cost": 0.0,
        "glial_delivered": eval_deliv,
        "timely_warnings": int((requested[assess] & world.warning[assess]).sum()),
        "false_alarms": int((requested[assess] & ~world.warning[assess]).sum()),
        "ledger_error": float(error),
    }


def _summarize(
    rows: list[dict],
    arms: tuple[str, ...],
    contrasts: list[tuple[str, str, str, tuple[str, ...] | None]],
) -> dict:
    metrics = [k for k in rows[0]["arms"][arms[0]].keys() if k != "ledger_error"]
    summary = {arm: {m: mean(r["arms"][arm][m] for r in rows) for m in metrics} for arm in arms}
    comp = {}
    for label, a, b, pf in contrasts:
        g_s: dict[int, list[float]] = {}
        g_e: dict[int, list[float]] = {}
        for r in rows:
            if pf and r["profile"] not in pf:
                continue
            g_s.setdefault(r["seed"], []).append(r["arms"][a]["score"] - r["arms"][b]["score"])
            g_e.setdefault(r["seed"], []).append(r["arms"][a]["essential"] - r["arms"][b]["essential"])
        ds = [mean(v) for v in g_s.values()]
        de = [mean(v) for v in g_e.values()]
        comp[label] = {
            "score": {"mean": mean(ds), "interval_95": cluster_interval(ds)},
            "essential": {"mean": mean(de), "interval_95": cluster_interval(de)},
        }
    return {
        "max_ledger_error": max(r["arms"][a]["ledger_error"] for r in rows for a in arms),
        "summary": summary,
        "comparisons": comp,
    }


def run_ei_myelin_suite(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    arms = (
        "local",
        "diffusive_ei",
        "uniform_1hop",
        "adaptive_1hop",
        "yoked_random_1hop",
        "block_disinhibit",
        "block_shunt",
        "oracle",
    )

    def prep(w: Environment, seed: int) -> dict[str, CircuitTrace]:
        z = np.zeros_like(w.inlet)
        return {
            "local": CircuitTrace(z, z),
            "diffusive_ei": simulate_ei_myelin(w, mode="diffusive", seed=seed),
            "uniform_1hop": simulate_ei_myelin(w, mode="uniform_1hop", seed=seed),
            "adaptive_1hop": simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed),
            "yoked_random_1hop": simulate_ei_myelin(w, mode="yoked_random_1hop", seed=seed),
            "block_disinhibit": simulate_ei_myelin(
                w, mode="adaptive_1hop", use_shunt=True, use_disinhibit=False, seed=seed
            ),
            "block_shunt": simulate_ei_myelin(
                w, mode="adaptive_1hop", use_shunt=False, use_disinhibit=False, seed=seed
            ),
            "oracle": CircuitTrace(w.warning.astype(float), z),
        }

    def eval_sheet(env_fn, label: str) -> dict:
        tun = [(w, prep(w, s)) for s in range(tuning_seeds) for p in PROFILES for w in [env_fn(s, p)]]
        settings: dict[str, Setting] = {}
        for arm in ("local", "diffusive_ei", "uniform_1hop", "adaptive_1hop", "yoked_random_1hop", "oracle"):
            cands = (1.0,) if arm == "local" else ((0.50,) if arm == "oracle" else (0.05, 0.10, 0.18, 0.28, 0.40))
            grid = [Setting(r, t) for r in (0.14, 0.32, 0.55, CAP) for t in cands]
            settings[arm] = max(
                grid, key=lambda st: mean(run_conserved_trial(w, arm, st, pr[arm])["score"] for w, pr in tun)
            )
        settings["block_disinhibit"] = settings["adaptive_1hop"]
        settings["block_shunt"] = settings["adaptive_1hop"]

        rows = []
        for seed in range(30_000, 30_000 + seeds):
            for p in PROFILES:
                w = env_fn(seed, p)
                pr = prep(w, seed)
                rows.append({
                    "seed": seed,
                    "profile": p,
                    "arms": {a: run_conserved_trial(w, a, settings[a], pr[a]) for a in arms},
                })
        out = _summarize(
            rows,
            arms,
            [
                ("adaptive_1hop_vs_local", "adaptive_1hop", "local", None),
                ("adaptive_1hop_vs_uniform_1hop", "adaptive_1hop", "uniform_1hop", None),
                ("adaptive_1hop_vs_yoked_random", "adaptive_1hop", "yoked_random_1hop", None),
                ("adaptive_1hop_vs_diffusive_ei", "adaptive_1hop", "diffusive_ei", None),
                ("adaptive_1hop_vs_block_disinhibit", "adaptive_1hop", "block_disinhibit", None),
                ("adaptive_1hop_vs_block_shunt", "adaptive_1hop", "block_shunt", None),
                ("background_adaptive_vs_diffusive", "adaptive_1hop", "diffusive_ei", ("background",)),
            ],
        )
        out["sheet"] = label
        out["settings"] = {k: asdict(v) for k, v in settings.items()}
        return out

    return {
        "sheet_24": eval_sheet(make_extended_environment, "6x4_24_cells"),
        "sheet_48": eval_sheet(make_large_environment, "12x4_48_cells_pace2"),
    }


def run_neurovascular_suite(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    arms = ("local", "adaptive_1hop", "nv_passive", "nv_coupled", "nv_yoked_shift", "nv_oracle")

    def prep(w: Environment, seed: int) -> dict[str, CircuitTrace]:
        z = np.zeros_like(w.inlet)
        a1 = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
        return {
            "local": CircuitTrace(z, z),
            "adaptive_1hop": a1,
            "nv_passive": CircuitTrace(z, z),
            "nv_coupled": a1,
            "nv_yoked_shift": a1,
            "nv_oracle": CircuitTrace(w.warning.astype(float), z),
        }

    tun = [(w, prep(w, s)) for s in range(tuning_seeds) for p in PROFILES for w in [make_large_environment(s, p)]]
    settings: dict[str, Setting] = {}
    for arm in ("local", "adaptive_1hop", "nv_passive", "nv_coupled", "nv_oracle"):
        cands = (
            (1.0,)
            if arm in ("local", "nv_passive")
            else ((0.50,) if arm == "nv_oracle" else (0.05, 0.10, 0.18, 0.28, 0.40))
        )
        grid = [Setting(r, t) for r in (0.14, 0.32, 0.55, CAP) for t in cands]
        settings[arm] = max(
            grid,
            key=lambda st: mean(
                run_neurovascular_trial(
                    w,
                    "local" if arm in ("local", "nv_passive") else ("oracle" if arm == "nv_oracle" else arm),
                    st,
                    pr[arm],
                    use_glia=arm.startswith("nv_"),
                    use_coupling=arm in ("nv_coupled", "nv_oracle"),
                )["score"]
                for w, pr in tun
            ),
        )
    settings["nv_yoked_shift"] = settings["nv_coupled"]

    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in PROFILES:
            w = make_large_environment(seed, p)
            pr = prep(w, seed)
            rows.append({
                "seed": seed,
                "profile": p,
                "arms": {
                    arm: run_neurovascular_trial(
                        w,
                        "local" if arm in ("local", "nv_passive") else ("oracle" if arm == "nv_oracle" else arm),
                        settings[arm],
                        pr[arm],
                        use_glia=arm.startswith("nv_"),
                        use_coupling=arm in ("nv_coupled", "nv_yoked_shift", "nv_oracle"),
                        shift_coupling=(arm == "nv_yoked_shift"),
                    )
                    for arm in arms
                },
            })

    out = _summarize(
        rows,
        arms,
        [
            ("nv_coupled_vs_local", "nv_coupled", "local", None),
            ("nv_coupled_vs_adaptive_1hop", "nv_coupled", "adaptive_1hop", None),
            ("nv_coupled_vs_nv_passive", "nv_coupled", "nv_passive", None),
            ("nv_coupled_vs_nv_yoked_shift", "nv_coupled", "nv_yoked_shift", None),
            ("nv_passive_vs_local", "nv_passive", "local", None),
        ],
    )
    out["settings"] = {k: asdict(v) for k, v in settings.items()}
    return out


def run_eligibility_suite(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    arms = (
        "local",
        "base_rate",
        "ei_rate_frozen",
        "ei_rate_elig_eta",
        "ei_rate_unelig_eta",
        "ei_rate_yoked_eta",
        "oracle",
    )

    def prep(w: Environment, seed: int) -> dict[str, tuple[CircuitTrace, np.ndarray | None]]:
        z = np.zeros_like(w.inlet)
        cues = calculate_cues(w)
        br = rate_learner_forecasts(w, cues.chemical)
        tr, p_el, mc, _ = simulate_eligibility_eta(w, eligibility_gate=True, online_eta=True, seed=seed)
        _, p_frz, _, _ = simulate_eligibility_eta(w, eligibility_gate=True, online_eta=False, seed=seed)
        _, p_un, _, _ = simulate_eligibility_eta(w, eligibility_gate=False, online_eta=True, seed=seed)
        _, p_yk, _, _ = simulate_eligibility_eta(
            w, eligibility_gate=True, online_eta=True, shift_meta=True, seed=seed
        )
        return {
            "local": (CircuitTrace(z, z), None),
            "base_rate": (CircuitTrace(br, z), None),
            "ei_rate_frozen": (CircuitTrace(p_frz, tr.upkeep), mc),
            "ei_rate_elig_eta": (CircuitTrace(p_el, tr.upkeep), mc),
            "ei_rate_unelig_eta": (CircuitTrace(p_un, tr.upkeep), mc),
            "ei_rate_yoked_eta": (CircuitTrace(p_yk, tr.upkeep), mc),
            "oracle": (CircuitTrace(w.warning.astype(float), z), None),
        }

    tun = [(w, prep(w, s)) for s in range(tuning_seeds) for p in PROFILES for w in [make_extended_environment(s, p)]]
    settings: dict[str, Setting] = {}
    for arm in ("local", "base_rate", "ei_rate_elig_eta", "oracle"):
        cands = (1.0,) if arm == "local" else ((0.50,) if arm == "oracle" else (0.08, 0.14, 0.20, 0.28, 0.36))
        grid = [Setting(r, t) for r in (0.14, 0.32, 0.55, CAP) for t in cands]
        settings[arm] = max(
            grid,
            key=lambda st: mean(
                run_conserved_trial(w, arm, st, pr[arm][0], extra_cost=pr[arm][1])["score"] for w, pr in tun
            ),
        )
    for ab in ("ei_rate_frozen", "ei_rate_unelig_eta", "ei_rate_yoked_eta"):
        settings[ab] = settings["ei_rate_elig_eta"]

    rows_std = []
    for seed in range(30_000, 30_000 + seeds):
        for p in PROFILES:
            w = make_extended_environment(seed, p)
            pr = prep(w, seed)
            rows_std.append({
                "seed": seed,
                "profile": p,
                "arms": {a: run_conserved_trial(w, a, settings[a], pr[a][0], extra_cost=pr[a][1]) for a in arms},
            })

    rows_tr = []
    for seed in range(30_000, 30_000 + seeds):
        w = make_unseen_geometry_environment(seed)
        pr = prep(w, seed)
        rows_tr.append({
            "seed": seed,
            "profile": "unseen_8x3",
            "arms": {a: run_conserved_trial(w, a, settings[a], pr[a][0], extra_cost=pr[a][1]) for a in arms},
        })

    return {
        "settings": {k: asdict(v) for k, v in settings.items()},
        "standard_24": _summarize(
            rows_std,
            arms,
            [
                ("elig_eta_vs_unelig_eta", "ei_rate_elig_eta", "ei_rate_unelig_eta", None),
                ("elig_eta_vs_frozen", "ei_rate_elig_eta", "ei_rate_frozen", None),
                ("elig_eta_vs_yoked_eta", "ei_rate_elig_eta", "ei_rate_yoked_eta", None),
                ("elig_eta_vs_base_rate", "ei_rate_elig_eta", "base_rate", None),
                ("reversed_elig_eta_vs_frozen", "ei_rate_elig_eta", "ei_rate_frozen", ("reversed",)),
                ("reversed_elig_eta_vs_base_rate", "ei_rate_elig_eta", "base_rate", ("reversed",)),
            ],
        ),
        "transfer_8x3": _summarize(
            rows_tr,
            arms,
            [
                ("elig_eta_vs_frozen", "ei_rate_elig_eta", "ei_rate_frozen", None),
                ("elig_eta_vs_yoked_eta", "ei_rate_elig_eta", "ei_rate_yoked_eta", None),
                ("elig_eta_vs_unelig_eta", "ei_rate_elig_eta", "ei_rate_unelig_eta", None),
                ("elig_eta_vs_local", "ei_rate_elig_eta", "local", None),
            ],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "ei_myelin", "neurovascular", "eligibility"), default="all")
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--tuning-seeds", type=int, default=4)
    args = parser.parse_args()

    out: dict = {"study": "cellular_mechanisms", "seeds": args.seeds, "tuning_seeds": args.tuning_seeds}
    if args.suite in ("all", "ei_myelin"):
        out["ei_myelin"] = run_ei_myelin_suite(args.seeds, args.tuning_seeds)
    if args.suite in ("all", "neurovascular"):
        out["neurovascular"] = run_neurovascular_suite(args.seeds, args.tuning_seeds)
    if args.suite in ("all", "eligibility"):
        out["eligibility"] = run_eligibility_suite(args.seeds, args.tuning_seeds)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Unified Trilogy Study: Earl K. Miller + Maxwell Ramstead + Michael Levin on a Conserved-Fuel Sheet.

Closes the three theoretical gaps between the oscillatory/workspace modules
(emergent_waves.py, inner_screen.py) and the conserved-fuel cellular sheets
(cellular_mechanisms_study.py, option5_two_tier_study.py):

  Suite 1 (Earl K. Miller — Brain Waves & Spatial Computing):
    Wires a live Kuramoto slow alpha/beta phase oscillator lattice (with beta-gamma
    push-pull and paid oscillator upkeep) directly into the 48-cell conserved sheet
    to gate InnerScreenWorkspace ignition. Tests against scrambled-phase (yoked)
    and slow planar delta-wave anesthesia (Miller & Brown) controls.

  Suite 2 (Maxwell Ramstead — Inner Screen Attribution & Multi-Consumer Covert Action):
    Tests mixed external crossing fronts (world_shock) and localized internal tile
    brownouts (internal_brownout). InnerScreenWorkspace emits a structured
    BroadcastRecord driving two consumers: (1) targeted adrenal circulatory
    mobilization on world shocks only (preserving refractory window on brownouts),
    and (2) covert mental action (targeted local depot rescue on brownouts +
    spatially focused front-sector circulatory routing on world shocks).

  Suite 3 (Michael Levin — Plastic Gap-Junction Compartments & Zero-Shot Lesion Detouring):
    Replaces rigid isolated 2x2 vascular tiles with activity-dependent astrocytic
    gap-junction conductances G_uv(t) (with upkeep + flow loss) that dynamically
    merge healthy and lesioned tiles around focal damage. Calibrated on unlesioned
    48-cell sheets and evaluated zero-shot with locked settings on unseen focal
    vascular knockouts and diagonal seam lesions.

  Suite 3b (Levin — Bioelectric control of those junctions):
    Runs bioelectric.py's voltage layer on the same 48 cells, with two-way energy
    coupling (each cell pays for its Na/K pump; an underpaid pump depolarizes it).
    Voltage gating either multiplies the fuel-rule conductances or replaces the rule
    with connexin expression that follows gating. Evaluated on the standard lesion and
    on a total knockout of the same tiles.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from math import pi
from statistics import mean

import numpy as np

from .cellular_mechanisms_study import (
    GLIAL_CARRY_COST,
    GLIAL_FLOW_LOSS,
    GLIAL_INLET_SHARE,
    GLIAL_MAX_DELIVERY,
    PROFILES,
    VASO_CUE_COST,
    CircuitTrace,
    _summarize,
    build_tile_map,
    make_large_environment,
    simulate_ei_myelin,
)
from .bioelectric import BIO, BioelectricTissue, grid_edges, stable_states
from .emergent_waves import ANESTHESIA_OMEGA, BASE_OMEGA, COUPLING_K, PHASE_LAG
from .inner_screen import InnerScreenWorkspace, PatchProposal
from .option5_two_tier_study import (
    ADRENAL_BROADCAST_COST,
    ADRENAL_REFRACTORY,
    ADRENAL_WINDOW,
    CIRC_LOSS,
    CIRC_MAX_TRANSFER,
    VAGAL_ESCALATION_COST,
    make_partitioned_large_environment,
)
from .transmitter_reserve_study import (
    CAP,
    CARRY_COST,
    EVALUATE,
    OPTIONAL,
    OPTIONAL_VALUE,
    TICKS,
    Environment,
    Setting,
)
from .transmitter_study import ESSENTIAL, FLOW_LOSS, RELEASE_COST

# Suite 1 (Earl K. Miller) constants
WAVE_UPKEEP_COST = 0.0002  # Per cell-tick metabolic upkeep for active slow oscillatory field.
WAVE_URGENCY_GAIN = 0.55
ANESTHESIA_STRENGTH = 0.90  # Strong slow planar delta entrainment (Miller & Brown).
MIN_TRAVELING_GRADIENT = 0.14  # Local traveling-wave phase gradient floor.
MIN_SHEET_GRADIENT = 0.10  # Sheet-wide traveling-wave gradient floor (collapses under flat delta).

# Suite 2 (Maxwell Ramstead) constants
BROWNOUT_LOCAL_RESCUE_COST = 0.006  # Cheap local tile cue vs. 0.26 systemic vagal+adrenal broadcast.
BROWNOUT_CELL_FLOOR = 0.36  # Trigger local depot top-up only for cells actually dipping low.
COVERT_SECTOR_PRIORITY = 3.0  # Spatial attention weight on attributed world-shock sector.

# Suite 3 (Michael Levin) constants
GAP_MAX_COND = 0.35  # Max inter-tile gap-junction transfer fraction per tick.
GAP_FLOW_LOSS = 0.04  # 4% transfer loss across astrocytic gap junctions.
GAP_UPKEEP_COST = 0.004  # Upkeep per active tile-tile gap junction per tick.
GAP_LEARN_RATE = 0.22
GAP_DECAY_RATE = 0.03

# Suite 3 bioelectric arms: the voltage layer of bioelectric.py on the same 48 cells.
# One trilogy tick is treated as one hour (the bioelectric layer's slow tick).
PUMP_FRACTION = 0.30  # share of a resting cell's essential ATP that runs the Na/K pump
CONNEXIN_TAU = 24.0  # ticks: connexin expression follows how open a junction is kept
TRILOGY_BIO = replace(BIO, s_drive=0.0, relax_steps=60)  # no polarity signal on this sheet
BIO_REST_MV = stable_states(TRILOGY_BIO.x_hi, TRILOGY_BIO)[0]  # resting voltage of a healthy cell
BIO_LEAK_REF = TRILOGY_BIO.g_leak * (TRILOGY_BIO.e_leak - BIO_REST_MV)  # its inward leak current
LESION_TILES = (2, 9)


def build_tile_adjacency(width: int = 12, height: int = 4) -> list[tuple[int, int]]:
    """Undirected nearest-neighbor adjacency pairs among 2x2 tiles."""
    tw, th = width // 2, height // 2
    edges: list[tuple[int, int]] = []
    for ty in range(th):
        for tx in range(tw):
            u = ty * tw + tx
            if tx + 1 < tw:
                edges.append((u, u + 1))
            if ty + 1 < th:
                edges.append((u, u + tw))
    return edges


# ---------------------------------------------------------------------------
# Suite 1: Earl K. Miller — Kuramoto Traveling Waves + Delta Anesthesia
# ---------------------------------------------------------------------------

def simulate_kuramoto_wave_field(
    world: Environment,
    trace: CircuitTrace,
    *,
    seed: int = 0,
    anesthesia_strength: float = 0.0,
    scramble_wave: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate local Kuramoto alpha/beta phase field with beta-gamma push-pull.

    Returns:
      wave_gate: (TICKS, size) continuous gate in [0, 1] combining phase openness,
                 local traveling-wave gradient, and sheet-wide traveling-wave support
                 (collapses when slow planar delta anesthesia flattens the sheet gradient).
      beta_power: (TICKS, size) local beta inhibitory power in [0.25, 1.0].
      order_param: (TICKS,) global Kuramoto coherence R.
      mean_grad: (TICKS,) mean nearest-neighbor spatial phase gradient.
    """
    size = world.inlet.shape[1]
    rng = np.random.default_rng(seed + 17_001)
    theta = rng.uniform(0.0, 2.0 * pi, size=size)
    omega = BASE_OMEGA + rng.normal(0.0, 0.03, size=size)
    beta = np.ones(size, dtype=float)
    anes_phase = 0.0

    wave_gate = np.zeros((TICKS, size), dtype=float)
    beta_hist = np.zeros((TICKS, size), dtype=float)
    order_param = np.zeros(TICKS, dtype=float)
    mean_grad = np.zeros(TICKS, dtype=float)

    for tick in range(TICKS):
        contacts = world.contacts[int(tick >= EVALUATE)]
        deg = np.maximum(contacts.sum(axis=1), 1.0)
        # Local fast-gamma content drive (strictly local: E/I drive + local shortage onset).
        gamma_local = np.clip(trace.drive[tick] + 0.8 * world.starts[tick].astype(float), 0.0, 1.5)
        # Beta-gamma push-pull: high local gamma suppresses local beta power.
        beta = np.clip(0.85 * beta + 0.15 * (1.0 - 0.65 * np.minimum(gamma_local, 1.0)), 0.25, 1.0)

        # Kuramoto phase update with urgency pacemaker shift + optional planar delta anesthesia.
        diff = theta[None, :] - theta[:, None] - PHASE_LAG
        coupling = (contacts * np.sin(diff)).sum(axis=1) / deg
        anes_pull = anesthesia_strength * np.sin(anes_phase - theta) if anesthesia_strength > 0.0 else 0.0
        theta = (
            theta + omega + COUPLING_K * coupling + WAVE_URGENCY_GAIN * gamma_local + anes_pull
        ) % (2.0 * pi)
        anes_phase = (anes_phase + ANESTHESIA_OMEGA) % (2.0 * pi)

        # Measure local and sheet-wide traveling-wave phase gradient.
        raw_diff = np.angle(np.exp(1j * (theta[None, :] - theta[:, None])))
        local_grad = (contacts * np.abs(raw_diff)).sum(axis=1) / deg
        mg = float(local_grad.mean())
        mean_grad[tick] = mg
        order_param[tick] = float(np.abs(np.mean(np.exp(1j * theta))))

        # Traveling-wave gate requires BOTH local gradient and non-collapsed sheet traveling wave
        # (under slow planar delta anesthesia, mg collapses below MIN_SHEET_GRADIENT).
        sheet_ok = float(np.clip((mg - MIN_SHEET_GRADIENT) / 0.06, 0.0, 1.0))
        grad_ok = np.clip((local_grad - MIN_TRAVELING_GRADIENT) / 0.35, 0.0, 1.0)
        stencil_open = np.clip(0.55 + 0.45 * np.cos(theta) + 0.35 * (1.0 - beta), 0.0, 1.0)
        wave_gate[tick] = sheet_ok * grad_ok * stencil_open
        beta_hist[tick] = beta

    if scramble_wave:
        # Yoked control: preserve exact marginal distribution of wave_gate in eval phase,
        # but break spatial-temporal alignment with traveling fronts.
        eval_slice = wave_gate[EVALUATE:].copy()
        flat = eval_slice.ravel()
        rng.shuffle(flat)
        wave_gate[EVALUATE:] = flat.reshape(eval_slice.shape)

    return wave_gate, beta_hist, order_param, mean_grad


def run_wave_two_tier_trial(
    world: Environment,
    setting: Setting,
    trace: CircuitTrace,
    *,
    seed: int = 0,
    width: int = 12,
    height: int = 4,
    use_adrenal: bool = True,
    use_wave: bool = True,
    anesthesia_strength: float = 0.0,
    scramble_wave: bool = False,
) -> dict:
    """Conserved-fuel 48-cell trial with live Kuramoto wave-gated InnerScreenWorkspace."""
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(width, height)
    tile_cap = 4.0 * CAP * 0.55

    if use_wave:
        wave_gate, _, order_param, mean_grad = simulate_kuramoto_wave_field(
            world,
            trace,
            seed=seed,
            anesthesia_strength=anesthesia_strength,
            scramble_wave=scramble_wave,
        )
    else:
        wave_gate = np.ones((TICKS, size), dtype=float)
        order_param = np.zeros(TICKS, dtype=float)
        mean_grad = np.zeros(TICKS, dtype=float)

    ws = InnerScreenWorkspace()
    adrenal_fire = np.zeros(TICKS, dtype=bool)
    vagal_sent = np.zeros(TICKS, dtype=bool)
    last_fire = -ADRENAL_REFRACTORY
    recent_starts = np.zeros(size, dtype=int)

    if use_adrenal:
        for tick in range(TICKS):
            contacts = world.contacts[int(tick >= EVALUATE)]
            st = world.starts[tick]
            nbr_recent = (contacts @ (recent_starts > 0).astype(float)) > 0
            candidates = np.where(st & nbr_recent)[0]
            if len(candidates) > 0 and (tick - last_fire) >= ADRENAL_REFRACTORY:
                best_origin = int(candidates[int(np.argmax(wave_gate[tick, candidates]))])
                wg = float(wave_gate[tick, best_origin])
                vagal_sent[tick] = True
                prop = PatchProposal(
                    patch_id=int(tile_of[best_origin]),
                    origin=best_origin,
                    kind="world_shock",
                    urgency=0.85,
                    precision=0.90,
                    wave_gate=wg,
                    neighbor_healthy=False,
                )
                if ws.contest([prop], tick=tick):
                    adrenal_fire[tick] = True
                    last_fire = tick
            recent_starts = np.maximum(recent_starts - 1, 0)
            recent_starts[st] = 3

    primed = np.zeros(TICKS, dtype=bool)
    rem = 0
    for tick in range(TICKS):
        if adrenal_fire[tick]:
            rem = ADRENAL_WINDOW
        if rem > 0:
            primed[tick] = True
            rem -= 1

    cell_stock = np.full(size, 0.45 * (1.0 - GLIAL_INLET_SHARE))
    glial_stock = np.zeros(n_tiles)
    for i in range(size):
        glial_stock[tile_of[i]] += 0.45 * GLIAL_INLET_SHARE

    deliver_t1 = np.zeros(size)
    deliver_t2 = np.zeros(size)

    essential = optional = cell_carry = glial_carry = forwarding = glial_loss = circ_loss = 0.0
    spent_rel = spent_upk = spent_vaso = spent_adrenal = spent_wave = cell_over = 0.0
    eval_ess = eval_opt = eval_deliv = eval_circ = 0.0
    eval_ignitions = eval_hits = eval_false = 0
    stock_at_eval = 0.0
    release_cost = world.releases * RELEASE_COST

    for tick in range(TICKS):
        if tick == EVALUATE:
            stock_at_eval = float(
                cell_stock.sum() + glial_stock.sum() + deliver_t1.sum() + deliver_t2.sum()
            )

        cell_stock += deliver_t1
        if tick >= EVALUATE:
            eval_deliv += float(deliver_t1.sum())
        deliver_t1 = deliver_t2
        deliver_t2 = np.zeros(size)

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

        if use_wave:
            p_wave = np.minimum(np.full(size, WAVE_UPKEEP_COST), np.maximum(cell_stock, 0.0))
            cell_stock -= p_wave
            spent_wave += float(p_wave.sum())

        sys_cost_per_cell = 0.0
        if vagal_sent[tick]:
            sys_cost_per_cell += VAGAL_ESCALATION_COST / size
        if adrenal_fire[tick]:
            sys_cost_per_cell += ADRENAL_BROADCAST_COST / size
            if tick >= EVALUATE:
                eval_ignitions += 1
        if sys_cost_per_cell > 0.0:
            p_sys = np.minimum(np.full(size, sys_cost_per_cell), np.maximum(cell_stock, 0.0))
            cell_stock -= p_sys
            spent_adrenal += float(p_sys.sum())

        # Local ENS trigger (untouched by anesthesia — spinal/enteric reflexes remain intact).
        requested = (trace.drive[tick] >= setting.threshold) & ~world.shortage[tick]
        if tick >= EVALUATE:
            eval_hits += int((requested & world.warning[tick]).sum())
            eval_false += int((requested & ~world.warning[tick]).sum())

        p_vaso = np.minimum(np.where(requested, VASO_CUE_COST, 0.0), np.maximum(cell_stock, 0.0))
        cell_stock -= p_vaso

        if primed[tick]:
            active_tiles = np.zeros(n_tiles, dtype=bool)
            for t_id in range(n_tiles):
                members = np.where(tile_of == t_id)[0]
                if (world.shortage[tick, members] | requested[members]).any():
                    active_tiles[t_id] = True
            donor_floor = 0.45 * tile_cap
            avail = np.where(
                ~active_tiles,
                np.minimum(CIRC_MAX_TRANSFER, np.maximum(glial_stock - donor_floor, 0.0)),
                0.0,
            )
            need = np.where(
                active_tiles,
                np.minimum(CIRC_MAX_TRANSFER, np.maximum(tile_cap - glial_stock, 0.0)),
                0.0,
            )
            total_avail = float(avail.sum())
            total_need = float(need.sum())
            if total_avail > 0.0 and total_need > 0.0:
                gross_to_take = min(total_avail, total_need / (1.0 - CIRC_LOSS))
                taken_vec = avail * (gross_to_take / total_avail)
                glial_stock -= taken_vec
                loss_c = CIRC_LOSS * gross_to_take
                net_pool = gross_to_take - loss_c
                circ_loss += loss_c
                glial_stock += need * (net_pool / total_need)
                if tick >= EVALUATE:
                    eval_circ += net_pool

        want = np.where(world.shortage[tick] | requested, GLIAL_MAX_DELIVERY, 0.0)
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
        deliver_t2 += dispatched_gross - loss
        glial_loss += float(loss.sum())

        reserve_target = np.where(requested | world.shortage[tick], CAP, setting.reserve)
        contacts = world.contacts[int(tick >= EVALUATE)]
        flow = contacts * 0.06 * np.maximum(cell_stock[:, None] - cell_stock[None, :], 0.0)
        cell_stock += (1.0 - FLOW_LOSS) * flow.sum(axis=0) - flow.sum(axis=1)
        served = np.minimum(ESSENTIAL, cell_stock)
        cell_stock -= served
        work = np.minimum(OPTIONAL, np.maximum(cell_stock - reserve_target, 0.0))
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

    final_total = float(cell_stock.sum() + glial_stock.sum() + deliver_t1.sum() + deliver_t2.sum())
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
            + circ_loss
            + spent_rel
            + spent_upk
            + spent_vaso
            + spent_adrenal
            + spent_wave
            + cell_over
        )
    )
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "glial_delivered": eval_deliv,
        "circ_mobilized": eval_circ,
        "ignitions": float(eval_ignitions),
        "timely_warnings": eval_hits,
        "false_alarms": eval_false,
        "order_param": float(order_param[EVALUATE:].mean()),
        "phase_gradient": float(mean_grad[EVALUATE:].mean()),
        "ledger_error": float(error),
    }


def run_miller_wave_suite(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    """Suite 1: Earl K. Miller Kuramoto traveling waves + delta anesthesia dissociation."""
    arms = ("ens_only", "wave_two_tier", "wave_scrambled", "wave_anesthesia")

    def eval_arm(w: Environment, arm: str, st: Setting, tr: CircuitTrace, seed: int) -> dict:
        if arm == "ens_only":
            return run_wave_two_tier_trial(w, st, tr, seed=seed, use_adrenal=False, use_wave=False)
        if arm == "wave_two_tier":
            return run_wave_two_tier_trial(w, st, tr, seed=seed, use_adrenal=True, use_wave=True)
        if arm == "wave_scrambled":
            return run_wave_two_tier_trial(
                w, st, tr, seed=seed, use_adrenal=True, use_wave=True, scramble_wave=True
            )
        if arm == "wave_anesthesia":
            return run_wave_two_tier_trial(
                w,
                st,
                tr,
                seed=seed,
                use_adrenal=True,
                use_wave=True,
                anesthesia_strength=ANESTHESIA_STRENGTH,
            )
        raise ValueError(arm)

    tun = [
        (s, w, simulate_ei_myelin(w, mode="adaptive_1hop", seed=s))
        for s in range(tuning_seeds)
        for p in PROFILES
        for w in [make_large_environment(s, p)]
    ]
    grid = [Setting(r, t) for r in (0.14, 0.32, 0.55, CAP) for t in (0.05, 0.10, 0.18, 0.28)]
    settings: dict[str, Setting] = {}
    for arm in ("ens_only", "wave_two_tier"):
        settings[arm] = max(
            grid, key=lambda st: mean(eval_arm(w, arm, st, tr, s)["score"] for s, w, tr in tun)
        )
    settings["wave_scrambled"] = settings["wave_two_tier"]
    settings["wave_anesthesia"] = settings["wave_two_tier"]

    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in PROFILES:
            w = make_large_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {arm: eval_arm(w, arm, settings[arm], tr, seed) for arm in arms},
                }
            )

    res = _summarize(
        rows,
        arms,
        [
            ("wave_vs_ens_only", "wave_two_tier", "ens_only", None),
            ("wave_vs_scrambled", "wave_two_tier", "wave_scrambled", None),
            ("wave_vs_anesthesia", "wave_two_tier", "wave_anesthesia", None),
            ("anesthesia_vs_ens_only", "wave_anesthesia", "ens_only", None),
        ],
    )
    res["settings"] = {k: asdict(v) for k, v in settings.items()}
    return res


# ---------------------------------------------------------------------------
# Suite 2: Maxwell Ramstead — Mixed Brownout vs. World-Shock Attribution
# ---------------------------------------------------------------------------

def make_mixed_brownout_environment(
    seed: int, profile: str, width: int = 12, height: int = 4
) -> tuple[Environment, np.ndarray]:
    """48-cell sheet with localized single-tile internal brownouts injected before/between fronts.

    Returns (env, brownout_mask) where brownout_mask is (TICKS, size) bool marking local
    single-tile inlet drops (75% inlet loss for 6 ticks while neighboring tiles remain healthy).
    """
    env = make_large_environment(seed, profile, width=width, height=height)
    size = env.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(width, height)
    rng = np.random.default_rng(seed + 42_007)

    inlet = env.inlet.copy()
    brownout = np.zeros((TICKS, size), dtype=bool)

    b_ticks = np.linspace(EVALUATE + 8, TICKS - 20, 6, dtype=int)
    for bt in b_ticks:
        t_id = int(rng.integers(0, n_tiles))
        members = np.where(tile_of == t_id)[0]
        if not env.shortage[bt, members].any():
            end = min(bt + 6, TICKS)
            inlet[bt:end, members] *= 0.25
            brownout[bt:end, members] = True

    return (
        Environment(inlet, env.starts, env.shortage, env.warning, env.contacts, env.noise, env.releases),
        brownout,
    )


def run_ramstead_attribution_trial(
    world: Environment,
    brownout: np.ndarray,
    setting: Setting,
    trace: CircuitTrace,
    *,
    width: int = 12,
    height: int = 4,
    use_workspace: bool = True,
    use_attribution: bool = True,
    use_covert: bool = True,
    yoke_attribution: bool = False,
    seed: int = 0,
) -> dict:
    """Conserved-fuel test of Ramstead's InnerScreenWorkspace attribution & multi-consumer covert action."""
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(width, height)
    tile_edges = build_tile_adjacency(width, height)
    tile_nbrs: list[list[int]] = [[] for _ in range(n_tiles)]
    for u, v in tile_edges:
        tile_nbrs[u].append(v)
        tile_nbrs[v].append(u)
    tile_cap = 4.0 * CAP * 0.55

    ws = InnerScreenWorkspace()
    adrenal_fire = np.zeros(TICKS, dtype=bool)
    vagal_sent = np.zeros(TICKS, dtype=bool)
    local_brownout_rescue = np.zeros((TICKS, n_tiles), dtype=bool)
    covert_focus_tiles = np.zeros((TICKS, n_tiles), dtype=bool)
    last_adrenal = -ADRENAL_REFRACTORY
    recent_starts = np.zeros(size, dtype=int)
    rng = np.random.default_rng(seed + 55_001)

    eval_world_ign = eval_brownout_attr = 0

    if use_workspace:
        for tick in range(TICKS):
            contacts = world.contacts[int(tick >= EVALUATE)]
            st = world.starts[tick]
            nbr_recent = (contacts @ (recent_starts > 0).astype(float)) > 0
            crossing = np.where(st & nbr_recent)[0]

            brownout_onset = (
                brownout[tick] & (~brownout[tick - 1] if tick > 0 else np.ones(size, dtype=bool))
            )
            b_cells = np.where(brownout_onset)[0]

            proposals: list[PatchProposal] = []
            if len(crossing) > 0:
                origin = int(crossing[0])
                t_id = int(tile_of[origin])
                proposals.append(
                    PatchProposal(
                        patch_id=t_id,
                        origin=origin,
                        kind="world_shock",
                        urgency=0.85,
                        precision=0.90,
                        wave_gate=1.0,
                        neighbor_healthy=False,
                    )
                )
            elif len(b_cells) > 0:
                origin = int(b_cells[0])
                t_id = int(tile_of[origin])
                nbr_stressed = any(
                    world.shortage[tick, tile_of == nt].any() or brownout[tick, tile_of == nt].any()
                    for nt in tile_nbrs[t_id]
                )
                proposals.append(
                    PatchProposal(
                        patch_id=t_id,
                        origin=origin,
                        kind="brownout" if use_attribution else "world_shock",
                        urgency=0.65,
                        precision=0.85,
                        wave_gate=1.0,
                        neighbor_healthy=(not nbr_stressed) if use_attribution else False,
                    )
                )

            if proposals:
                vagal_sent[tick] = True
                records = ws.contest(proposals, tick=tick)
                if records:
                    rec = records[0]
                    attr = rec.attribution
                    if yoke_attribution and attr in ("world_shock", "internal_brownout"):
                        attr = "internal_brownout" if rng.random() < 0.5 else "world_shock"

                    if attr == "world_shock" and (tick - last_adrenal) >= ADRENAL_REFRACTORY:
                        adrenal_fire[tick] = True
                        last_adrenal = tick
                        if tick >= EVALUATE:
                            eval_world_ign += 1
                        # Consumer 2a (covert spatial attention): prioritize circulatory refilling
                        # toward the attributed world-shock sector and its neighbors.
                        if use_covert:
                            end = min(tick + ADRENAL_WINDOW, TICKS)
                            covert_focus_tiles[tick:end, rec.patch_id] = True
                            for nt in tile_nbrs[rec.patch_id]:
                                covert_focus_tiles[tick:end, nt] = True
                    elif attr == "internal_brownout":
                        if tick >= EVALUATE:
                            eval_brownout_attr += 1
                        # Consumer 2b (covert local depot rescue): rescue low-stock cells inside
                        # the brownout tile using its own depot without triggering adrenal refractory.
                        if use_covert:
                            end = min(tick + 6, TICKS)
                            local_brownout_rescue[tick:end, rec.patch_id] = True

            recent_starts = np.maximum(recent_starts - 1, 0)
            recent_starts[st] = 3

    primed = np.zeros(TICKS, dtype=bool)
    rem = 0
    for tick in range(TICKS):
        if adrenal_fire[tick]:
            rem = ADRENAL_WINDOW
        if rem > 0:
            primed[tick] = True
            rem -= 1

    cell_stock = np.full(size, 0.45 * (1.0 - GLIAL_INLET_SHARE))
    glial_stock = np.zeros(n_tiles)
    for i in range(size):
        glial_stock[tile_of[i]] += 0.45 * GLIAL_INLET_SHARE

    deliver_t1 = np.zeros(size)
    deliver_t2 = np.zeros(size)

    essential = optional = cell_carry = glial_carry = forwarding = glial_loss = circ_loss = 0.0
    spent_rel = spent_upk = spent_vaso = spent_adrenal = spent_covert = cell_over = 0.0
    eval_ess = eval_opt = eval_circ = 0.0
    stock_at_eval = 0.0
    release_cost = world.releases * RELEASE_COST

    for tick in range(TICKS):
        if tick == EVALUATE:
            stock_at_eval = float(
                cell_stock.sum() + glial_stock.sum() + deliver_t1.sum() + deliver_t2.sum()
            )

        cell_stock += deliver_t1
        deliver_t1 = deliver_t2
        deliver_t2 = np.zeros(size)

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

        sys_cost_per_cell = 0.0
        if vagal_sent[tick]:
            sys_cost_per_cell += VAGAL_ESCALATION_COST / size
        if adrenal_fire[tick]:
            sys_cost_per_cell += ADRENAL_BROADCAST_COST / size
        if sys_cost_per_cell > 0.0:
            p_sys = np.minimum(np.full(size, sys_cost_per_cell), np.maximum(cell_stock, 0.0))
            cell_stock -= p_sys
            spent_adrenal += float(p_sys.sum())

        # Covert local brownout rescue: only dispatch depot top-up for cells dipping below floor.
        rescue_cells = local_brownout_rescue[tick, tile_of] & (cell_stock < BROWNOUT_CELL_FLOOR)
        if rescue_cells.any():
            p_cov = np.minimum(
                np.where(rescue_cells, BROWNOUT_LOCAL_RESCUE_COST / 4.0, 0.0),
                np.maximum(cell_stock, 0.0),
            )
            cell_stock -= p_cov
            spent_covert += float(p_cov.sum())

        requested = (trace.drive[tick] >= setting.threshold) & ~world.shortage[tick]
        p_vaso = np.minimum(np.where(requested, VASO_CUE_COST, 0.0), np.maximum(cell_stock, 0.0))
        cell_stock -= p_vaso

        # Consumer 1: Adrenal circulatory mobilization (with covert spatial sector priority).
        if primed[tick]:
            active_tiles = np.zeros(n_tiles, dtype=bool)
            for t_id in range(n_tiles):
                members = np.where(tile_of == t_id)[0]
                if (world.shortage[tick, members] | requested[members] | rescue_cells[members]).any():
                    active_tiles[t_id] = True
            donor_floor = 0.45 * tile_cap
            avail = np.where(
                ~active_tiles,
                np.minimum(CIRC_MAX_TRANSFER, np.maximum(glial_stock - donor_floor, 0.0)),
                0.0,
            )
            need = np.where(
                active_tiles,
                np.minimum(CIRC_MAX_TRANSFER, np.maximum(tile_cap - glial_stock, 0.0)),
                0.0,
            )
            # Covert spatial priority weights circulation toward the attributed world-shock sector.
            weights = np.where(covert_focus_tiles[tick], COVERT_SECTOR_PRIORITY, 1.0)
            weighted_need = need * weights
            total_avail = float(avail.sum())
            total_need = float(need.sum())
            if total_avail > 0.0 and total_need > 0.0:
                gross_to_take = min(total_avail, total_need / (1.0 - CIRC_LOSS))
                glial_stock -= avail * (gross_to_take / total_avail)
                loss_c = CIRC_LOSS * gross_to_take
                net_pool = gross_to_take - loss_c
                circ_loss += loss_c
                # Allocate respecting per-tile room cap while prioritizing covert_focus_tiles.
                alloc = np.minimum(need, weighted_need * (net_pool / max(float(weighted_need.sum()), 1e-12)))
                rem_pool = net_pool - float(alloc.sum())
                if rem_pool > 1e-12:
                    leftover = np.maximum(need - alloc, 0.0)
                    l_sum = float(leftover.sum())
                    if l_sum > 1e-12:
                        alloc += leftover * min(1.0, rem_pool / l_sum)
                glial_stock += alloc
                if tick >= EVALUATE:
                    eval_circ += float(alloc.sum())

        want = np.where(world.shortage[tick] | requested | rescue_cells, GLIAL_MAX_DELIVERY, 0.0)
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
        deliver_t2 += dispatched_gross - loss
        glial_loss += float(loss.sum())

        reserve_target = np.where(requested | world.shortage[tick], CAP, setting.reserve)
        contacts = world.contacts[int(tick >= EVALUATE)]
        flow = contacts * 0.06 * np.maximum(cell_stock[:, None] - cell_stock[None, :], 0.0)
        cell_stock += (1.0 - FLOW_LOSS) * flow.sum(axis=0) - flow.sum(axis=1)
        served = np.minimum(ESSENTIAL, cell_stock)
        cell_stock -= served
        work = np.minimum(OPTIONAL, np.maximum(cell_stock - reserve_target, 0.0))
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

    final_total = float(cell_stock.sum() + glial_stock.sum() + deliver_t1.sum() + deliver_t2.sum())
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
            + circ_loss
            + spent_rel
            + spent_upk
            + spent_vaso
            + spent_adrenal
            + spent_covert
            + cell_over
        )
    )
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "circ_mobilized": eval_circ,
        "world_ignitions": float(eval_world_ign),
        "brownout_attributions": float(eval_brownout_attr),
        "ledger_error": float(error),
    }


def run_ramstead_attribution_suite(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    """Suite 2: Ramstead InnerScreenWorkspace attribution + multi-consumer covert action."""
    arms = (
        "ens_only",
        "ramstead_full",
        "ramstead_blind_broadcast",
        "ramstead_no_covert",
        "ramstead_yoked_attr",
    )

    def eval_arm(
        w: Environment, br: np.ndarray, arm: str, st: Setting, tr: CircuitTrace, seed: int
    ) -> dict:
        if arm == "ens_only":
            return run_ramstead_attribution_trial(w, br, st, tr, use_workspace=False, seed=seed)
        if arm == "ramstead_full":
            return run_ramstead_attribution_trial(
                w, br, st, tr, use_workspace=True, use_attribution=True, use_covert=True, seed=seed
            )
        if arm == "ramstead_blind_broadcast":
            return run_ramstead_attribution_trial(
                w, br, st, tr, use_workspace=True, use_attribution=False, use_covert=False, seed=seed
            )
        if arm == "ramstead_no_covert":
            return run_ramstead_attribution_trial(
                w, br, st, tr, use_workspace=True, use_attribution=True, use_covert=False, seed=seed
            )
        if arm == "ramstead_yoked_attr":
            return run_ramstead_attribution_trial(
                w,
                br,
                st,
                tr,
                use_workspace=True,
                use_attribution=True,
                use_covert=True,
                yoke_attribution=True,
                seed=seed,
            )
        raise ValueError(arm)

    tun = []
    for s in range(tuning_seeds):
        for p in PROFILES:
            w, br = make_mixed_brownout_environment(s, p)
            tun.append((s, w, br, simulate_ei_myelin(w, mode="adaptive_1hop", seed=s)))

    grid = [Setting(r, t) for r in (0.14, 0.32, 0.55, CAP) for t in (0.05, 0.10, 0.18, 0.28)]
    settings: dict[str, Setting] = {}
    for arm in ("ens_only", "ramstead_full", "ramstead_blind_broadcast"):
        settings[arm] = max(
            grid, key=lambda st: mean(eval_arm(w, br, arm, st, tr, s)["score"] for s, w, br, tr in tun)
        )
    settings["ramstead_no_covert"] = settings["ramstead_full"]
    settings["ramstead_yoked_attr"] = settings["ramstead_full"]

    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in PROFILES:
            w, br = make_mixed_brownout_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {arm: eval_arm(w, br, arm, settings[arm], tr, seed) for arm in arms},
                }
            )

    res = _summarize(
        rows,
        arms,
        [
            ("ramstead_vs_ens_only", "ramstead_full", "ens_only", None),
            ("ramstead_vs_blind_broadcast", "ramstead_full", "ramstead_blind_broadcast", None),
            ("ramstead_vs_no_covert", "ramstead_full", "ramstead_no_covert", None),
            ("ramstead_vs_yoked_attr", "ramstead_full", "ramstead_yoked_attr", None),
        ],
    )
    res["settings"] = {k: asdict(v) for k, v in settings.items()}
    return res


# ---------------------------------------------------------------------------
# Suite 3: Michael Levin — Plastic Gap-Junction Compartments & Unseen Lesions
# ---------------------------------------------------------------------------

def make_lesioned_environment(
    seed: int, profile: str, width: int = 12, height: int = 4, knockout: float = 0.80
) -> Environment:
    """Unseen focal lesion: full central seam cut + vascular supply knockout (default 80%) in 2 central tiles."""
    env = make_partitioned_large_environment(seed, profile, width=width, height=height)
    tile_of, _ = build_tile_map(width, height)
    inlet = env.inlet.copy()
    for t_id in (2, 9):
        members = np.where(tile_of == t_id)[0]
        inlet[EVALUATE:, members] *= 1.0 - knockout
    return Environment(
        inlet, env.starts, env.shortage, env.warning, env.contacts, env.noise, env.releases
    )


def run_levin_plastic_trial(
    world: Environment,
    setting: Setting,
    trace: CircuitTrace,
    *,
    width: int = 12,
    height: int = 4,
    use_adrenal: bool = True,
    gap_mode: str = "plastic",  # "none", "uniform", "plastic", "yoked", "bio_gated", "bio_replaced"
    seed: int = 0,
) -> dict:
    """Conserved-fuel trial with activity-dependent astrocytic gap-junction compartments.

    The two bioelectric modes run bioelectric.py's voltage layer on the 48 cells, with
    energy flowing both ways: each cell pays for its Na/K pump out of its own fuel (more
    when its inward leak current is larger), and a pump that cannot be paid for runs
    down the cell's ion gradients and depolarizes it.

    * ``bio_gated``: the plastic fuel-asymmetry rule sets G_uv as before, then voltage
      gating closes it by exp(-(dV/v_gj)^2) averaged over the cell junctions that cross
      the tile boundary.
    * ``bio_replaced``: no fuel rule. Each cell junction's connexin level consolidates
      toward how open voltage gating keeps it (time constant CONNEXIN_TAU), and G_uv is
      GAP_MAX_COND times the mean open fraction across the boundary.
    """
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(width, height)
    tile_edges = build_tile_adjacency(width, height)
    n_edges = len(tile_edges)
    tile_cap = 4.0 * CAP * 0.55

    ws = InnerScreenWorkspace()
    adrenal_fire = np.zeros(TICKS, dtype=bool)
    vagal_sent = np.zeros(TICKS, dtype=bool)
    last_fire = -ADRENAL_REFRACTORY
    recent_starts = np.zeros(size, dtype=int)

    if use_adrenal:
        for tick in range(TICKS):
            contacts = world.contacts[int(tick >= EVALUATE)]
            st = world.starts[tick]
            nbr_recent = (contacts @ (recent_starts > 0).astype(float)) > 0
            candidates = np.where(st & nbr_recent)[0]
            if len(candidates) > 0 and (tick - last_fire) >= ADRENAL_REFRACTORY:
                origin = int(candidates[0])
                vagal_sent[tick] = True
                prop = PatchProposal(
                    patch_id=int(tile_of[origin]),
                    origin=origin,
                    kind="world_shock",
                    urgency=0.85,
                    precision=0.90,
                    wave_gate=1.0,
                    neighbor_healthy=False,
                )
                if ws.contest([prop], tick=tick):
                    adrenal_fire[tick] = True
                    last_fire = tick
            recent_starts = np.maximum(recent_starts - 1, 0)
            recent_starts[st] = 3

    primed = np.zeros(TICKS, dtype=bool)
    rem = 0
    for tick in range(TICKS):
        if adrenal_fire[tick]:
            rem = ADRENAL_WINDOW
        if rem > 0:
            primed[tick] = True
            rem -= 1

    cell_stock = np.full(size, 0.45 * (1.0 - GLIAL_INLET_SHARE))
    glial_stock = np.zeros(n_tiles)
    for i in range(size):
        glial_stock[tile_of[i]] += 0.45 * GLIAL_INLET_SHARE

    if gap_mode == "uniform":
        gap_g = np.full(n_edges, GAP_MAX_COND, dtype=float)
    else:
        gap_g = np.zeros(n_edges, dtype=float)
    rng = np.random.default_rng(seed + 77_003)
    yoked_perm = rng.permutation(n_edges)

    deliver_t1 = np.zeros(size)
    deliver_t2 = np.zeros(size)

    bio = gap_mode in ("bio_gated", "bio_replaced")
    if bio:
        tissue = BioelectricTissue(size, grid_edges(width, height), TRILOGY_BIO,
                                   v=np.full(size, BIO_REST_MV), x=np.full(size, TRILOGY_BIO.x_hi))
        if gap_mode == "bio_replaced":
            tissue.junction = np.full(len(tissue.edges), 0.5)  # connexin level, consolidates
        edge_index = {pair: k for k, pair in enumerate(tile_edges)}
        crossing: list[list[int]] = [[] for _ in range(n_edges)]
        for ce, (a, b) in enumerate(tissue.edges):
            ta, tb = int(tile_of[a]), int(tile_of[b])
            if ta != tb:
                crossing[edge_index[(min(ta, tb), max(ta, tb))]].append(ce)
        crossing_idx = [np.array(c, dtype=int) for c in crossing]
        lesion_cells = np.isin(tile_of, LESION_TILES)
        spent_pump = 0.0
        bio_gate_sum = bio_depol_lesion = bio_depol_other = 0.0
        bio_pump_low = 0.0
        bio_eval_ticks = 0

    essential = optional = cell_carry = glial_carry = forwarding = glial_loss = circ_loss = 0.0
    gap_loss = spent_gap_upk = spent_rel = spent_upk = spent_vaso = spent_adrenal = cell_over = 0.0
    eval_ess = eval_opt = eval_gap_flow = 0.0
    stock_at_eval = 0.0
    release_cost = world.releases * RELEASE_COST

    for tick in range(TICKS):
        if tick == EVALUATE:
            stock_at_eval = float(
                cell_stock.sum() + glial_stock.sum() + deliver_t1.sum() + deliver_t2.sum()
            )

        cell_stock += deliver_t1
        deliver_t1 = deliver_t2
        deliver_t2 = np.zeros(size)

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

        sys_cost_per_cell = 0.0
        if vagal_sent[tick]:
            sys_cost_per_cell += VAGAL_ESCALATION_COST / size
        if adrenal_fire[tick]:
            sys_cost_per_cell += ADRENAL_BROADCAST_COST / size
        if sys_cost_per_cell > 0.0:
            p_sys = np.minimum(np.full(size, sys_cost_per_cell), np.maximum(cell_stock, 0.0))
            cell_stock -= p_sys
            spent_adrenal += float(p_sys.sum())

        requested = (trace.drive[tick] >= setting.threshold) & ~world.shortage[tick]
        p_vaso = np.minimum(np.where(requested, VASO_CUE_COST, 0.0), np.maximum(cell_stock, 0.0))
        cell_stock -= p_vaso

        if bio:
            dv = tissue.v[tissue.edges[:, 0]] - tissue.v[tissue.edges[:, 1]]
            gate_cell = np.exp(-(dv / TRILOGY_BIO.v_gj) ** 2)
            if gap_mode == "bio_replaced":
                keep = 1.0 - np.exp(-1.0 / CONNEXIN_TAU)
                tissue.junction = tissue.junction + (gate_cell - tissue.junction) * keep
                open_cell = tissue.junction * gate_cell
                gap_g = GAP_MAX_COND * np.array([open_cell[c].mean() for c in crossing_idx])
            tile_gate = np.array([gate_cell[c].mean() for c in crossing_idx])
            if tick >= EVALUATE:
                bio_gate_sum += float(tile_gate.mean())

        if gap_mode != "none":
            if gap_mode == "yoked":
                eff_g = gap_g[yoked_perm]
            elif gap_mode == "bio_gated":
                eff_g = gap_g * tile_gate
            else:
                eff_g = gap_g
            upk_per_tile = np.zeros(n_tiles)
            for idx, (u, v) in enumerate(tile_edges):
                if eff_g[idx] > 0.0:
                    c = 0.5 * GAP_UPKEEP_COST * (eff_g[idx] / GAP_MAX_COND)
                    upk_per_tile[u] += c
                    upk_per_tile[v] += c
            p_gupk = np.minimum(upk_per_tile, np.maximum(glial_stock, 0.0))
            glial_stock -= p_gupk
            spent_gap_upk += float(p_gupk.sum())

            delta_g = np.zeros(n_tiles)
            out_gross = np.zeros(n_tiles)
            edge_flux = np.zeros(n_edges)
            for idx, (u, v) in enumerate(tile_edges):
                if eff_g[idx] <= 0.0:
                    continue
                diff = glial_stock[u] - glial_stock[v]
                if abs(diff) > 0.15 * tile_cap:
                    flux = 0.25 * eff_g[idx] * diff
                    edge_flux[idx] = flux
                    if flux > 0:
                        out_gross[u] += flux
                    else:
                        out_gross[v] += -flux
            scale_tile = np.where(
                out_gross > 0.0, np.minimum(1.0, glial_stock / np.maximum(out_gross, 1e-12)), 1.0
            )
            for idx, (u, v) in enumerate(tile_edges):
                flux = edge_flux[idx]
                if flux > 0:
                    gross = flux * scale_tile[u]
                    loss_e = GAP_FLOW_LOSS * gross
                    delta_g[u] -= gross
                    delta_g[v] += gross - loss_e
                    gap_loss += loss_e
                    if tick >= EVALUATE:
                        eval_gap_flow += gross - loss_e
                elif flux < 0:
                    gross = (-flux) * scale_tile[v]
                    loss_e = GAP_FLOW_LOSS * gross
                    delta_g[v] -= gross
                    delta_g[u] += gross - loss_e
                    gap_loss += loss_e
                    if tick >= EVALUATE:
                        eval_gap_flow += gross - loss_e
            glial_stock += delta_g

            if gap_mode in ("plastic", "yoked", "bio_gated"):
                for idx, (u, v) in enumerate(tile_edges):
                    asym = abs(glial_stock[u] - glial_stock[v]) / tile_cap
                    if asym > 0.22:
                        gap_g[idx] = min(GAP_MAX_COND, gap_g[idx] + GAP_LEARN_RATE * asym)
                    else:
                        gap_g[idx] = max(0.0, gap_g[idx] - GAP_DECAY_RATE * GAP_MAX_COND)

        if primed[tick]:
            active_tiles = np.zeros(n_tiles, dtype=bool)
            for t_id in range(n_tiles):
                members = np.where(tile_of == t_id)[0]
                if (world.shortage[tick, members] | requested[members]).any():
                    active_tiles[t_id] = True
            donor_floor = 0.45 * tile_cap
            avail = np.where(
                ~active_tiles,
                np.minimum(CIRC_MAX_TRANSFER, np.maximum(glial_stock - donor_floor, 0.0)),
                0.0,
            )
            need = np.where(
                active_tiles,
                np.minimum(CIRC_MAX_TRANSFER, np.maximum(tile_cap - glial_stock, 0.0)),
                0.0,
            )
            total_avail = float(avail.sum())
            total_need = float(need.sum())
            if total_avail > 0.0 and total_need > 0.0:
                gross_to_take = min(total_avail, total_need / (1.0 - CIRC_LOSS))
                glial_stock -= avail * (gross_to_take / total_avail)
                loss_c = CIRC_LOSS * gross_to_take
                net_pool = gross_to_take - loss_c
                circ_loss += loss_c
                glial_stock += need * (net_pool / total_need)

        low_cell = cell_stock < 0.25
        want = np.where(world.shortage[tick] | requested | low_cell, GLIAL_MAX_DELIVERY, 0.0)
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
        deliver_t2 += dispatched_gross - loss
        glial_loss += float(loss.sum())

        reserve_target = np.where(requested | world.shortage[tick], CAP, setting.reserve)
        contacts = world.contacts[int(tick >= EVALUATE)]
        flow = contacts * 0.06 * np.maximum(cell_stock[:, None] - cell_stock[None, :], 0.0)
        cell_stock += (1.0 - FLOW_LOSS) * flow.sum(axis=0) - flow.sum(axis=1)
        if bio:
            # The pump's cost scales with the inward leak it must balance.
            inward = (TRILOGY_BIO.g_leak * tissue.g_leak_scale
                      * np.maximum(tissue.c * TRILOGY_BIO.e_leak - tissue.v, 0.0))
            need = PUMP_FRACTION * ESSENTIAL * inward / BIO_LEAK_REF
            rest_need = (1.0 - PUMP_FRACTION) * ESSENTIAL
            # A short cell rations ATP across all its essential work, the pump included.
            share = np.minimum(1.0, np.maximum(cell_stock, 0.0) / np.maximum(need + rest_need, 1e-12))
            paid = need * share
            cell_stock -= paid
            power = np.where(need > 0.0, paid / np.maximum(need, 1e-12), 1.0)
            tissue.relax(power, electrical_s=3600.0)
            tissue.consolidate(1.0)
            # Up to the resting pump share counts as essential work; pumping beyond it
            # (a larger Na load) is an extra cost, not extra service.
            credited = np.minimum(paid, PUMP_FRACTION * ESSENTIAL)
            spent_pump += float((paid - credited).sum())
            rest = np.minimum(rest_need * share, np.maximum(cell_stock, 0.0))
            cell_stock -= rest
            served = credited + rest
            if tick >= EVALUATE:
                depol = tissue.depolarized
                bio_depol_lesion += float(depol[lesion_cells].mean())
                bio_depol_other += float(depol[~lesion_cells].mean())
                bio_pump_low += float((power < 0.99).mean())
                bio_eval_ticks += 1
        else:
            served = np.minimum(ESSENTIAL, cell_stock)
            cell_stock -= served
        work = np.minimum(OPTIONAL, np.maximum(cell_stock - reserve_target, 0.0))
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

    final_total = float(cell_stock.sum() + glial_stock.sum() + deliver_t1.sum() + deliver_t2.sum())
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
            + circ_loss
            + gap_loss
            + spent_gap_upk
            + (spent_pump if bio else 0.0)
            + spent_rel
            + spent_upk
            + spent_vaso
            + spent_adrenal
            + cell_over
        )
    )
    out = {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "gap_flow": eval_gap_flow,
        "mean_gap_g": float(gap_g.mean()),
        "ledger_error": float(error),
    }
    if bio:
        ticks = max(bio_eval_ticks, 1)
        out.update({
            "mean_tile_gate": bio_gate_sum / ticks,
            "lesion_depolarized": bio_depol_lesion / ticks,
            "other_depolarized": bio_depol_other / ticks,
            "pump_short_fraction": bio_pump_low / ticks,
            "extra_pump_cost": spent_pump,
        })
    return out


def run_levin_plastic_suite(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    """Suite 3: Calibrate on unlesioned 48-cell sheets, evaluate zero-shot on unseen focal lesions."""
    arms = (
        "static_ens",
        "static_two_tier",
        "uniform_gap_two_tier",
        "levin_plastic_full",
        "levin_yoked_gap",
    )

    def eval_arm(w: Environment, arm: str, st: Setting, tr: CircuitTrace, seed: int) -> dict:
        if arm == "static_ens":
            return run_levin_plastic_trial(w, st, tr, use_adrenal=False, gap_mode="none", seed=seed)
        if arm == "static_two_tier":
            return run_levin_plastic_trial(w, st, tr, use_adrenal=True, gap_mode="none", seed=seed)
        if arm == "uniform_gap_two_tier":
            return run_levin_plastic_trial(w, st, tr, use_adrenal=True, gap_mode="uniform", seed=seed)
        if arm == "levin_plastic_full":
            return run_levin_plastic_trial(w, st, tr, use_adrenal=True, gap_mode="plastic", seed=seed)
        if arm == "levin_yoked_gap":
            return run_levin_plastic_trial(w, st, tr, use_adrenal=True, gap_mode="yoked", seed=seed)
        raise ValueError(arm)

    tun = [
        (s, w, simulate_ei_myelin(w, mode="adaptive_1hop", seed=s))
        for s in range(tuning_seeds)
        for p in PROFILES
        for w in [make_large_environment(s, p)]
    ]
    grid = [Setting(r, t) for r in (0.14, 0.32, 0.55, CAP) for t in (0.05, 0.10, 0.18, 0.28)]
    settings: dict[str, Setting] = {}
    for arm in ("static_ens", "static_two_tier", "levin_plastic_full"):
        settings[arm] = max(
            grid, key=lambda st: mean(eval_arm(w, arm, st, tr, s)["score"] for s, w, tr in tun)
        )
    settings["uniform_gap_two_tier"] = settings["levin_plastic_full"]
    settings["levin_yoked_gap"] = settings["levin_plastic_full"]

    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in PROFILES:
            w = make_lesioned_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {arm: eval_arm(w, arm, settings[arm], tr, seed) for arm in arms},
                }
            )

    res = _summarize(
        rows,
        arms,
        [
            ("levin_vs_static_ens", "levin_plastic_full", "static_ens", None),
            ("levin_vs_static_two_tier", "levin_plastic_full", "static_two_tier", None),
            ("levin_vs_uniform_gap", "levin_plastic_full", "uniform_gap_two_tier", None),
            ("levin_vs_yoked_gap", "levin_plastic_full", "levin_yoked_gap", None),
        ],
    )
    res["settings"] = {k: asdict(v) for k, v in settings.items()}
    return res


def run_levin_bioelectric_suite(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    """Suite 3b: the bioelectric voltage layer controlling the plastic gap-junction compartments.

    Same calibration (unlesioned sheets, seeds 0..tuning_seeds-1) and held-out seeds as
    Suite 3. Each arm's setting is tuned on its own. Evaluated zero-shot on the standard
    lesion (80% vascular knockout in tiles 2 and 9) and on a total knockout of the same
    tiles, where starving cells can no longer pay for their pumps.
    """
    arms = (
        "static_two_tier",
        "uniform_gap_two_tier",
        "levin_plastic_full",
        "levin_bio_gated",
        "levin_bio_replaced",
    )
    modes = {"static_two_tier": "none", "uniform_gap_two_tier": "uniform", "levin_plastic_full": "plastic",
             "levin_bio_gated": "bio_gated", "levin_bio_replaced": "bio_replaced"}

    def eval_arm(w: Environment, arm: str, st: Setting, tr: CircuitTrace, seed: int) -> dict:
        return run_levin_plastic_trial(w, st, tr, use_adrenal=True, gap_mode=modes[arm], seed=seed)

    tun = [
        (s, w, simulate_ei_myelin(w, mode="adaptive_1hop", seed=s))
        for s in range(tuning_seeds)
        for p in PROFILES
        for w in [make_large_environment(s, p)]
    ]
    grid = [Setting(r, t) for r in (0.14, 0.32, 0.55, CAP) for t in (0.05, 0.10, 0.18, 0.28)]
    settings: dict[str, Setting] = {}
    for arm in ("static_two_tier", "levin_plastic_full", "levin_bio_gated", "levin_bio_replaced"):
        settings[arm] = max(
            grid, key=lambda st: mean(eval_arm(w, arm, st, tr, s)["score"] for s, w, tr in tun)
        )
    settings["uniform_gap_two_tier"] = settings["levin_plastic_full"]

    comparisons = [
        ("bio_gated_vs_plastic", "levin_bio_gated", "levin_plastic_full", None),
        ("bio_replaced_vs_uniform", "levin_bio_replaced", "uniform_gap_two_tier", None),
        ("bio_replaced_vs_plastic", "levin_bio_replaced", "levin_plastic_full", None),
        ("bio_gated_vs_static", "levin_bio_gated", "static_two_tier", None),
        ("bio_replaced_vs_static", "levin_bio_replaced", "static_two_tier", None),
    ]
    out: dict = {"settings": {k: asdict(v) for k, v in settings.items()}, "lesions": {}}
    for name, knockout in (("standard_80", 0.80), ("total_100", 1.00)):
        rows = []
        for seed in range(30_000, 30_000 + seeds):
            for p in PROFILES:
                w = make_lesioned_environment(seed, p, knockout=knockout)
                tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
                rows.append({"seed": seed, "profile": p,
                             "arms": {arm: eval_arm(w, arm, settings[arm], tr, seed) for arm in arms}})
        res = _summarize(rows, arms, comparisons)
        extra = ("mean_tile_gate", "lesion_depolarized", "other_depolarized", "pump_short_fraction",
                 "extra_pump_cost")
        res["bioelectric"] = {arm: {m: mean(r["arms"][arm][m] for r in rows) for m in extra}
                              for arm in ("levin_bio_gated", "levin_bio_replaced")}
        out["lesions"][name] = res
    return out


def _print_suite_text(title: str, res: dict) -> None:
    print(f"\n================ {title} ================")
    print(f"Max ledger error: {res['max_ledger_error']:.3e}")
    for arm, m in res["summary"].items():
        extras = " | ".join(
            f"{k}={v:.2f}"
            for k, v in m.items()
            if k not in ("score", "essential", "ledger_error")
        )
        print(f"  {arm:26s} | score={m['score']:7.2f} | ess={m['essential']:7.2f} | {extras}")
    print("  --- Paired 95% CIs ---")
    for k, v in res["comparisons"].items():
        s, e = v["score"], v["essential"]
        print(
            f"  {k:32s} | dScore={s['mean']:+6.2f}"
            f" [{s['interval_95'][0]:+6.2f}, {s['interval_95'][1]:+6.2f}] | dEss={e['mean']:+6.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "miller", "ramstead", "levin", "levin_bio"), default="all")
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--tuning-seeds", type=int, default=4)
    parser.add_argument("--format", choices=("json", "text"), default="json")
    args = parser.parse_args()

    out: dict = {"study": "unified_trilogy", "seeds": args.seeds, "tuning_seeds": args.tuning_seeds}
    if args.suite in ("all", "miller"):
        out["miller_waves"] = run_miller_wave_suite(args.seeds, args.tuning_seeds)
    if args.suite in ("all", "ramstead"):
        out["ramstead_attribution"] = run_ramstead_attribution_suite(args.seeds, args.tuning_seeds)
    if args.suite in ("all", "levin"):
        out["levin_plastic"] = run_levin_plastic_suite(args.seeds, args.tuning_seeds)
    if args.suite in ("all", "levin_bio"):
        out["levin_bioelectric"] = run_levin_bioelectric_suite(args.seeds, args.tuning_seeds)

    if args.format == "text":
        if "miller_waves" in out:
            _print_suite_text(
                "SUITE 1 (Earl K. Miller): Kuramoto Waves + Delta Anesthesia", out["miller_waves"]
            )
        if "ramstead_attribution" in out:
            _print_suite_text(
                "SUITE 2 (Maxwell Ramstead): Brownout vs. World-Shock Attribution + Covert Action",
                out["ramstead_attribution"],
            )
        if "levin_plastic" in out:
            _print_suite_text(
                "SUITE 3 (Michael Levin): Plastic Gap-Junction Compartments (Zero-Shot Focal Lesion)",
                out["levin_plastic"],
            )
        if "levin_bioelectric" in out:
            for name, res in out["levin_bioelectric"]["lesions"].items():
                _print_suite_text(f"SUITE 3b (Levin, bioelectric junctions): lesion {name}", res)
    else:
        print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

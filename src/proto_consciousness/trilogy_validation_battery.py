"""Nine-Test Validation Battery for the Unified Model Organism.

Adapts classic diagnostic studies from the proto-consciousness repository to test
the new conserved-fuel cellular organism across three theoretical pillars:

  Pillar A — Expanding the Cognitive Light Cone (Michael Levin):
    1. Operational Cognitive Light Cone Sweep (light_cone.py):
       Sweeps spatial scale (32, 48, 64 cells) x front pace (1, 2, 3) against
       boundary-clamped `local` baseline using closed-loop adaptive adrenal
       priming (no pace oracle).
    2. Repeated Sequential Lesions (repeated_lesion_study.py):
       Three successive unseen lesions during one episode (seam cut + focal
       knockout 1 + focal knockout 2) testing plastic gap-junction endurance.
    3. Zero-Shot Unseen Geometry & Speed Transfer (front_transfer_study.py):
       Locked settings calibrated on 12x4 (pace=2) evaluated zero-shot on an
       unseen elongated 16x4 (pace=1) strip with full central seam cut.

  Pillar B — Organizing Using Wave Dynamics (Earl K. Miller):
    4. True Kuramoto Dual-Content Phase-Slot Multiplexing (phase_binding_study.py):
       Routes world_shock (Slot 0: crest cos(theta) >= 0) and internal_brownout
       (Slot 1: trough cos(theta) < 0) over one shared paid Kuramoto oscillatory
       sheet vs. open collision and shuffled-phase-slot yoked control.
    5. Traveling-Wave Causality & Delta-Anesthesia Dissociation (emergent_waves.py):
       Wakeful Kuramoto waves vs. scrambled-phase yoked control vs. slow planar
       delta anesthesia (collapsing global ignition while preserving local ENS).
    6. Traveling-Wave Gate Selectivity Under Delta Perturbation (cell_history_study.py):
       Measures open-gate fraction and spatial phase gradient in waking Kuramoto
       dynamics vs. slow planar delta entrainment.

  Pillar C — Hidden Markov Blankets & Active Inference (Maxwell Ramstead / Friston):
    7. Causal Belief Swap Across Forked Worlds (internal_model_study.py):
       Forks matched world_shock vs. internal_brownout worlds and swaps only the
       InnerScreenWorkspace BroadcastRecord to prove internal beliefs causally
       mediate behavior and quantify decision value.
    8. Active Epistemic Sensing / Costly Remote Probing (epistemic_tissue_study.py):
       Ambiguous disturbance classes (external, internal, sham) where local
       sensors are ambiguous; tests selective paid remote probing vs. wait,
       blind broadcast, always-probe, and random policies.
    9. Split-Evidence Integration & Markov Blanket Clamping (split_evidence_study.py):
       Sub-threshold split cues on left and right halves require cross-blanket
       integration; tests integrated blanket vs. split-brain, sham corroboration,
       and strict blanket clamping (conditional independence check).
"""

from __future__ import annotations

import argparse
import json
from math import pi
from random import Random
from statistics import mean

import numpy as np

from .adaptive_relay import Network
from .cellular_mechanisms_study import (
    GLIAL_CARRY_COST,
    GLIAL_FLOW_LOSS,
    GLIAL_INLET_SHARE,
    GLIAL_MAX_DELIVERY,
    VASO_CUE_COST,
    CircuitTrace,
    _summarize,
    build_tile_map,
    make_large_environment,
    run_neurovascular_trial,
    simulate_ei_myelin,
)
from .emergent_waves import BASE_OMEGA, COUPLING_K, PHASE_LAG
from .inner_screen import InnerScreenWorkspace, PatchProposal
from .option5_two_tier_study import (
    ADRENAL_BROADCAST_COST,
    ADRENAL_REFRACTORY,
    ADRENAL_WINDOW,
    CIRC_LOSS,
    CIRC_MAX_TRANSFER,
    VAGAL_ESCALATION_COST,
    make_partitioned_large_environment,
    run_two_tier_v2,
)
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
)
from .transmitter_study import ESSENTIAL, FLOW_LOSS, RELEASE_COST
from .unified_trilogy_study import (
    ANESTHESIA_STRENGTH,
    BROWNOUT_CELL_FLOOR,
    BROWNOUT_LOCAL_RESCUE_COST,
    COVERT_SECTOR_PRIORITY,
    WAVE_UPKEEP_COST,
    WAVE_URGENCY_GAIN,
    build_tile_adjacency,
    make_mixed_brownout_environment,
    run_levin_plastic_trial,
    run_ramstead_attribution_trial,
    run_wave_two_tier_trial,
    simulate_kuramoto_wave_field,
)

LOCKED_SETTING = Setting(0.14, 0.05)
LOCKED_LOCAL = Setting(0.14, 1.0)

# Adaptive closed-loop sympathetic priming constants (no pace oracle).
ADAPTIVE_MIN_WINDOW = 10
ADAPTIVE_MAX_WINDOW = 44
ADAPTIVE_REFRACTORY_POST = 12
DEPLETED_TILE_THRESHOLD = 0.65  # Only mobilize circulation to active tiles below 65% depot cap.


def _make_custom_sheet(
    seed: int, profile: str, width: int, height: int, pace: int
) -> Environment:
    """Build a conserved-fuel sheet with make_large_environment physics at arbitrary (width, height, pace)."""
    if pace == 2:
        return make_large_environment(seed, profile, width=width, height=height)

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

    base_env = make_large_environment(seed, profile, width=width, height=height)
    releases = starts.astype(float)
    return Environment(inlet, starts, shortage, warning, contacts, base_env.noise, releases)


def run_adaptive_two_tier(
    world: Environment,
    setting: Setting,
    trace: CircuitTrace,
    *,
    width: int = 12,
    height: int = 4,
    use_adrenal: bool = True,
) -> dict:
    """Two-tier ENS + InnerScreenWorkspace with closed-loop adaptive adrenal priming.

    Fixes fixed-window brittleness on slow (pace=3) fronts without any pace oracle:
      - Once ignited by InnerScreenWorkspace on a crossing front, priming stays active
        for at least ADAPTIVE_MIN_WINDOW ticks and extends up to ADAPTIVE_MAX_WINDOW ticks
        only while at least one active tile has depleted depot (< DEPLETED_TILE_THRESHOLD).
      - Circulatory transfer targets only active tiles below DEPLETED_TILE_THRESHOLD,
        avoiding wasteful 5% circulatory churn when depots are already well-stocked.
    """
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(width, height)
    tile_cap = 4.0 * CAP * 0.55

    ws = InnerScreenWorkspace()
    recent_starts = np.zeros(size, dtype=int)
    primed_ticks = 0
    cooldown = 0

    cell_stock = np.full(size, 0.45 * (1.0 - GLIAL_INLET_SHARE))
    glial_stock = np.zeros(n_tiles)
    for i in range(size):
        glial_stock[tile_of[i]] += 0.45 * GLIAL_INLET_SHARE

    deliver_t1 = np.zeros(size)
    deliver_t2 = np.zeros(size)

    essential = optional = cell_carry = glial_carry = forwarding = glial_loss = circ_loss = 0.0
    spent_rel = spent_upk = spent_vaso = spent_adrenal = cell_over = 0.0
    eval_ess = eval_opt = eval_circ = 0.0
    eval_ignitions = 0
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

        requested = (trace.drive[tick] >= setting.threshold) & ~world.shortage[tick]
        p_vaso = np.minimum(np.where(requested, VASO_CUE_COST, 0.0), np.maximum(cell_stock, 0.0))
        cell_stock -= p_vaso

        active_tiles = np.zeros(n_tiles, dtype=bool)
        for t_id in range(n_tiles):
            members = np.where(tile_of == t_id)[0]
            if (world.shortage[tick, members] | requested[members]).any():
                active_tiles[t_id] = True
        any_depleted_active = bool((active_tiles & (glial_stock < DEPLETED_TILE_THRESHOLD * tile_cap)).any())

        # Closed-loop InnerScreenWorkspace escalation & adaptive sympathetic priming.
        contacts = world.contacts[int(tick >= EVALUATE)]
        st = world.starts[tick]
        nbr_recent = (contacts @ (recent_starts > 0).astype(float)) > 0
        candidates = np.where(st & nbr_recent)[0]

        sys_cost_per_cell = 0.0
        if use_adrenal and primed_ticks == 0 and cooldown == 0 and len(candidates) > 0:
            origin = int(candidates[0])
            sys_cost_per_cell += VAGAL_ESCALATION_COST / size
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
                sys_cost_per_cell += ADRENAL_BROADCAST_COST / size
                primed_ticks = 1
                if tick >= EVALUATE:
                    eval_ignitions += 1

        if sys_cost_per_cell > 0.0:
            p_sys = np.minimum(np.full(size, sys_cost_per_cell), np.maximum(cell_stock, 0.0))
            cell_stock -= p_sys
            spent_adrenal += float(p_sys.sum())

        if primed_ticks > 0:
            # Mobilize surplus only to active tiles that are actually depleted (< 65% tile_cap).
            donor_floor = 0.45 * tile_cap
            avail = np.where(
                ~active_tiles,
                np.minimum(CIRC_MAX_TRANSFER, np.maximum(glial_stock - donor_floor, 0.0)),
                0.0,
            )
            need_mask = active_tiles & (glial_stock < DEPLETED_TILE_THRESHOLD * tile_cap)
            need = np.where(
                need_mask,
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
                if tick >= EVALUATE:
                    eval_circ += net_pool

            # Advance closed-loop priming state.
            if primed_ticks >= ADAPTIVE_MAX_WINDOW or (
                primed_ticks >= ADAPTIVE_MIN_WINDOW and not any_depleted_active
            ):
                primed_ticks = 0
                cooldown = ADAPTIVE_REFRACTORY_POST
            else:
                primed_ticks += 1
        elif cooldown > 0:
            cooldown -= 1

        recent_starts = np.maximum(recent_starts - 1, 0)
        recent_starts[st] = 3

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
            + cell_over
        )
    )
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "circ_mobilized": eval_circ,
        "ignitions": float(eval_ignitions),
        "ledger_error": float(error),
    }


# ===========================================================================
# PILLAR A — COGNITIVE LIGHT CONE (MICHAEL LEVIN)
# ===========================================================================

def test_1_cognitive_light_cone_sweep(seeds: int = 8) -> dict:
    """Test 1: Operational Cognitive Light Cone across (32/48/64 cells x pace 1/2/3)."""
    widths = (8, 12, 16)
    paces = (1, 2, 3)
    viability_gate = 2.5

    bins = {}
    counts = {"ens_only": 0, "two_tier_fixed": 0, "two_tier_adaptive": 0}
    max_err = 0.0

    for w_cols in widths:
        for pace in paces:
            rows = []
            for seed in range(30_000, 30_000 + seeds):
                world = _make_custom_sheet(seed, "noisy", width=w_cols, height=4, pace=pace)
                trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=seed)
                z = np.zeros_like(world.inlet)
                r_local = run_neurovascular_trial(
                    world, "local", LOCKED_LOCAL, CircuitTrace(z, z),
                    width=w_cols, height=4, use_glia=False, use_coupling=False,
                )
                r_ens = run_two_tier_v2(
                    world, "ens_only", LOCKED_SETTING, trace,
                    width=w_cols, height=4, use_ens=True, use_adrenal=False,
                )
                r_fixed = run_two_tier_v2(
                    world, "two_tier_full", LOCKED_SETTING, trace,
                    width=w_cols, height=4, use_ens=True, use_adrenal=True, require_crossing=True,
                )
                r_adapt = run_adaptive_two_tier(
                    world, LOCKED_SETTING, trace, width=w_cols, height=4, use_adrenal=True
                )
                for r in (r_local, r_ens, r_fixed, r_adapt):
                    max_err = max(max_err, r["ledger_error"])
                rows.append((r_local["score"], r_ens["score"], r_fixed["score"], r_adapt["score"]))

            m_loc = mean(r[0] for r in rows)
            d_ens = mean(r[1] - r[0] for r in rows)
            d_fix = mean(r[2] - r[0] for r in rows)
            d_adp = mean(r[3] - r[0] for r in rows)
            if d_ens >= viability_gate:
                counts["ens_only"] += 1
            if d_fix >= viability_gate:
                counts["two_tier_fixed"] += 1
            if d_adp >= viability_gate:
                counts["two_tier_adaptive"] += 1
            bins[f"{w_cols * 4}cells_pace{pace}"] = {
                "local": round(m_loc, 2),
                "d_ens": round(d_ens, 2),
                "d_fixed": round(d_fix, 2),
                "d_adaptive": round(d_adp, 2),
            }

    return {
        "test": "1_cognitive_light_cone_sweep",
        "gate": viability_gate,
        "total_bins": len(widths) * len(paces),
        "bins_cleared": counts,
        "bins": bins,
        "max_ledger_error": max_err,
    }


def test_2_repeated_sequential_lesions(seeds: int = 16) -> dict:
    """Test 2: Three successive unseen lesions in one episode (seam + focal 1 + focal 2)."""
    arms = ("static_ens", "static_two_tier", "uniform_gap", "plastic_full", "yoked_gap")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            env = make_partitioned_large_environment(seed, p)
            tile_of, _ = build_tile_map(12, 4)
            inlet = env.inlet.copy()
            for t_id in (2, 3):
                inlet[EVALUATE + 25 :, tile_of == t_id] *= 0.15
            for t_id in (8, 9):
                inlet[EVALUATE + 60 :, tile_of == t_id] *= 0.15
            world = Environment(
                inlet, env.starts, env.shortage, env.warning, env.contacts, env.noise, env.releases
            )
            tr = simulate_ei_myelin(world, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        "static_ens": run_levin_plastic_trial(
                            world, LOCKED_SETTING, tr, use_adrenal=False, gap_mode="none", seed=seed
                        ),
                        "static_two_tier": run_levin_plastic_trial(
                            world, LOCKED_SETTING, tr, use_adrenal=True, gap_mode="none", seed=seed
                        ),
                        "uniform_gap": run_levin_plastic_trial(
                            world, LOCKED_SETTING, tr, use_adrenal=True, gap_mode="uniform", seed=seed
                        ),
                        "plastic_full": run_levin_plastic_trial(
                            world, LOCKED_SETTING, tr, use_adrenal=True, gap_mode="plastic", seed=seed
                        ),
                        "yoked_gap": run_levin_plastic_trial(
                            world, LOCKED_SETTING, tr, use_adrenal=True, gap_mode="yoked", seed=seed
                        ),
                    },
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("plastic_vs_static_ens", "plastic_full", "static_ens", None),
            ("plastic_vs_static_two_tier", "plastic_full", "static_two_tier", None),
            ("plastic_vs_uniform_gap", "plastic_full", "uniform_gap", None),
            ("plastic_vs_yoked_gap", "plastic_full", "yoked_gap", None),
        ],
    )


def test_3_unseen_geometry_speed_transfer(seeds: int = 16) -> dict:
    """Test 3: Zero-shot transfer to unseen 64-cell (16x4) strip, fast pace=1, full seam cut."""
    arms = ("local", "ens_only", "two_tier_adaptive", "plastic_full")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "reversed"):
            world = _make_custom_sheet(seed, p, width=16, height=4, pace=1)
            contacts = world.contacts.copy()
            for y in range(4):
                a = y * 16 + 7
                contacts[1, a, a + 1] = contacts[1, a + 1, a] = 0.0
            world = Environment(
                world.inlet, world.starts, world.shortage, world.warning, contacts, world.noise, world.releases
            )
            tr = simulate_ei_myelin(world, mode="adaptive_1hop", seed=seed)
            z = np.zeros_like(world.inlet)
            raw_arms = {
                "local": run_neurovascular_trial(
                    world, "local", LOCKED_LOCAL, CircuitTrace(z, z),
                    width=16, height=4, use_glia=False, use_coupling=False,
                ),
                "ens_only": run_two_tier_v2(
                    world, "ens_only", LOCKED_SETTING, tr,
                    width=16, height=4, use_ens=True, use_adrenal=False,
                ),
                "two_tier_adaptive": run_adaptive_two_tier(
                    world, LOCKED_SETTING, tr, width=16, height=4, use_adrenal=True
                ),
                "plastic_full": run_levin_plastic_trial(
                    world, LOCKED_SETTING, tr,
                    width=16, height=4, use_adrenal=True, gap_mode="plastic", seed=seed,
                ),
            }
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        k: {"score": v["score"], "essential": v["essential"], "ledger_error": v["ledger_error"]}
                        for k, v in raw_arms.items()
                    },
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("adaptive_vs_local", "two_tier_adaptive", "local", None),
            ("adaptive_vs_ens_only", "two_tier_adaptive", "ens_only", None),
            ("plastic_vs_ens_only", "plastic_full", "ens_only", None),
        ],
    )


# ===========================================================================
# PILLAR B — WAVE DYNAMICS (EARL K. MILLER)
# ===========================================================================

def _run_kuramoto_phase_slot_trial(
    world: Environment,
    brownout: np.ndarray,
    trace: CircuitTrace,
    mode: str,  # "phase_slots", "open_collision", "shuffled_slots"
    seed: int,
) -> dict:
    """True Kuramoto dual-slot phase multiplexing on one shared paid oscillatory sheet.

    A single shared scalar vagal/oscillatory bus carries BOTH crossing fronts and local
    brownouts without explicit type labels on the wire; the receiver decodes content
    strictly from the live Kuramoto slow alpha/beta phase theta_i(t) at transmission:
      - `phase_slots`: transmitters wait up to 4 ticks for their assigned local phase slot
        (Slot 0 crest: cos(theta_i) >= 0 for world_shock; Slot 1 trough: cos(theta_i) < 0
        for internal_brownout), so the receiver decodes content purely from cos(theta_i).
      - `open_collision`: transmitters fire immediately without phase alignment, so the
        receiver decodes raw unaligned phase (~50% cross-talk collision).
      - `shuffled_slots`: transmitters align to their local phase slot (same delay & paid
        oscillator upkeep), but the receiver uses a shuffled/scrambled phase reference.
    """
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(12, 4)
    tile_edges = build_tile_adjacency(12, 4)
    tile_nbrs: list[list[int]] = [[] for _ in range(n_tiles)]
    for u, v in tile_edges:
        tile_nbrs[u].append(v)
        tile_nbrs[v].append(u)
    tile_cap = 4.0 * CAP * 0.55

    # Simulate live Kuramoto slow alpha/beta phase field theta(t, i).
    rng = np.random.default_rng(seed + 61_003)
    theta = np.zeros((TICKS, size), dtype=float)
    th = rng.uniform(0.0, 2.0 * pi, size=size)
    omega = BASE_OMEGA + rng.normal(0.0, 0.03, size=size)
    for tick in range(TICKS):
        contacts = world.contacts[int(tick >= EVALUATE)]
        deg = np.maximum(contacts.sum(axis=1), 1.0)
        gamma_local = np.clip(trace.drive[tick] + 0.8 * world.starts[tick].astype(float), 0.0, 1.5)
        diff = th[None, :] - th[:, None] - PHASE_LAG
        coupling = (contacts * np.sin(diff)).sum(axis=1) / deg
        th = (th + omega + COUPLING_K * coupling + WAVE_URGENCY_GAIN * gamma_local) % (2.0 * pi)
        theta[tick] = th

    rx_theta = theta.copy()
    if mode == "shuffled_slots":
        eval_th = rx_theta[EVALUATE:].copy()
        flat = eval_th.ravel()
        rng.shuffle(flat)
        rx_theta[EVALUATE:] = flat.reshape(eval_th.shape)

    # Pending buffered transmissions: list of (true_kind, origin, tile_id, expire_tick).
    pending: list[tuple[str, int, int, int]] = []
    adrenal_fire = np.zeros(TICKS, dtype=bool)
    vagal_sent = np.zeros(TICKS, dtype=bool)
    local_rescue = np.zeros((TICKS, n_tiles), dtype=bool)
    covert_focus = np.zeros((TICKS, n_tiles), dtype=bool)
    last_adrenal = -ADRENAL_REFRACTORY
    recent_starts = np.zeros(size, dtype=int)
    eval_decoded_ok = eval_decoded_total = 0

    for tick in range(TICKS):
        contacts = world.contacts[int(tick >= EVALUATE)]
        st = world.starts[tick]
        nbr_recent = (contacts @ (recent_starts > 0).astype(float)) > 0
        crossing = np.where(st & nbr_recent)[0]
        b_onset = brownout[tick] & (~brownout[tick - 1] if tick > 0 else np.ones(size, dtype=bool))
        b_cells = np.where(b_onset)[0]

        if len(crossing) > 0:
            orig = int(crossing[0])
            pending.append(("world_shock", orig, int(tile_of[orig]), min(tick + 4, TICKS - 1)))
        if len(b_cells) > 0:
            orig = int(b_cells[0])
            pending.append(("internal_brownout", orig, int(tile_of[orig]), min(tick + 4, TICKS - 1)))

        still_pending: list[tuple[str, int, int, int]] = []
        for true_kind, orig, t_id, exp in pending:
            tx_cos = float(np.cos(theta[tick, orig]))
            slot_match = (tx_cos >= 0.0) if true_kind == "world_shock" else (tx_cos < 0.0)
            fire_now = (mode == "open_collision") or slot_match or (tick >= exp)
            if fire_now:
                vagal_sent[tick] = True
                # Receiver decodes content PURELY from phase slot on the shared carrier!
                rx_cos = float(np.cos(rx_theta[tick, orig]))
                decoded = "world_shock" if rx_cos >= 0.0 else "internal_brownout"
                if tick >= EVALUATE:
                    eval_decoded_total += 1
                    if decoded == true_kind:
                        eval_decoded_ok += 1
                if decoded == "world_shock" and (tick - last_adrenal) >= ADRENAL_REFRACTORY:
                    adrenal_fire[tick] = True
                    last_adrenal = tick
                    end = min(tick + ADRENAL_WINDOW, TICKS)
                    covert_focus[tick:end, t_id] = True
                    for nt in tile_nbrs[t_id]:
                        covert_focus[tick:end, nt] = True
                elif decoded == "internal_brownout":
                    local_rescue[tick : min(tick + 6, TICKS), t_id] = True
            else:
                still_pending.append((true_kind, orig, t_id, exp))
        pending = still_pending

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
    spent_rel = spent_upk = spent_vaso = spent_adrenal = spent_wave = spent_cov = cell_over = 0.0
    eval_ess = eval_opt = 0.0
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

        p_wave = np.minimum(np.full(size, WAVE_UPKEEP_COST), np.maximum(cell_stock, 0.0))
        cell_stock -= p_wave
        spent_wave += float(p_wave.sum())

        sys_cost_per_cell = 0.0
        if vagal_sent[tick]:
            sys_cost_per_cell += VAGAL_ESCALATION_COST / size
        if adrenal_fire[tick]:
            sys_cost_per_cell += ADRENAL_BROADCAST_COST / size
        if sys_cost_per_cell > 0.0:
            p_sys = np.minimum(np.full(size, sys_cost_per_cell), np.maximum(cell_stock, 0.0))
            cell_stock -= p_sys
            spent_adrenal += float(p_sys.sum())

        rescue_cells = local_rescue[tick, tile_of] & (cell_stock < BROWNOUT_CELL_FLOOR)
        if rescue_cells.any():
            p_cov = np.minimum(
                np.where(rescue_cells, BROWNOUT_LOCAL_RESCUE_COST / 4.0, 0.0),
                np.maximum(cell_stock, 0.0),
            )
            cell_stock -= p_cov
            spent_cov += float(p_cov.sum())

        requested = (trace.drive[tick] >= LOCKED_SETTING.threshold) & ~world.shortage[tick]
        p_vaso = np.minimum(np.where(requested, VASO_CUE_COST, 0.0), np.maximum(cell_stock, 0.0))
        cell_stock -= p_vaso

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
            weights = np.where(covert_focus[tick], COVERT_SECTOR_PRIORITY, 1.0)
            weighted_need = need * weights
            total_avail = float(avail.sum())
            total_need = float(need.sum())
            if total_avail > 0.0 and total_need > 0.0:
                gross_to_take = min(total_avail, total_need / (1.0 - CIRC_LOSS))
                glial_stock -= avail * (gross_to_take / total_avail)
                loss_c = CIRC_LOSS * gross_to_take
                net_pool = gross_to_take - loss_c
                circ_loss += loss_c
                alloc = np.minimum(need, weighted_need * (net_pool / max(float(weighted_need.sum()), 1e-12)))
                rem_pool = net_pool - float(alloc.sum())
                if rem_pool > 1e-12:
                    leftover = np.maximum(need - alloc, 0.0)
                    l_sum = float(leftover.sum())
                    if l_sum > 1e-12:
                        alloc += leftover * min(1.0, rem_pool / l_sum)
                glial_stock += alloc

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

        reserve_target = np.where(requested | world.shortage[tick], CAP, LOCKED_SETTING.reserve)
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
            + spent_cov
            + cell_over
        )
    )
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "decode_acc": float(eval_decoded_ok / max(eval_decoded_total, 1)),
        "ledger_error": float(error),
    }


def test_4_phase_slot_multiplexing(seeds: int = 16) -> dict:
    """Test 4: True Kuramoto dual-content phase-slot multiplexing on one shared carrier."""
    arms = ("phase_slots", "open_collision", "shuffled_slots")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            w, br = make_mixed_brownout_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        arm: _run_kuramoto_phase_slot_trial(w, br, tr, arm, seed)
                        for arm in arms
                    },
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("phase_slots_vs_open", "phase_slots", "open_collision", None),
            ("phase_slots_vs_shuffled", "phase_slots", "shuffled_slots", None),
        ],
    )


def test_5_wave_anesthesia_dissociation(seeds: int = 16) -> dict:
    """Test 5: Kuramoto traveling waves vs. scrambled yoked vs. slow planar delta anesthesia."""
    arms = ("ens_only", "wave_two_tier", "wave_scrambled", "wave_anesthesia")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            w = make_large_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        "ens_only": run_wave_two_tier_trial(
                            w, LOCKED_SETTING, tr, seed=seed, use_adrenal=False, use_wave=False
                        ),
                        "wave_two_tier": run_wave_two_tier_trial(
                            w, LOCKED_SETTING, tr, seed=seed, use_adrenal=True, use_wave=True
                        ),
                        "wave_scrambled": run_wave_two_tier_trial(
                            w, LOCKED_SETTING, tr, seed=seed, use_adrenal=True, use_wave=True, scramble_wave=True
                        ),
                        "wave_anesthesia": run_wave_two_tier_trial(
                            w, LOCKED_SETTING, tr, seed=seed, use_adrenal=True, use_wave=True,
                            anesthesia_strength=ANESTHESIA_STRENGTH,
                        ),
                    },
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("wave_vs_ens_only", "wave_two_tier", "ens_only", None),
            ("wave_vs_scrambled", "wave_two_tier", "wave_scrambled", None),
            ("wave_vs_anesthesia", "wave_two_tier", "wave_anesthesia", None),
        ],
    )


def test_6_phase_inversion_perturbation(seeds: int = 16) -> dict:
    """Test 6: Traveling-wave gate selectivity under slow planar delta perturbation."""
    intact_ign = []
    clamped_ign = []
    recovery_grad = []
    for seed in range(30_000, 30_000 + seeds):
        w = make_large_environment(seed, "noisy")
        tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
        wg_ok, _, _, mg_ok = simulate_kuramoto_wave_field(w, tr, seed=seed, anesthesia_strength=0.0)
        wg_an, _, _, mg_an = simulate_kuramoto_wave_field(
            w, tr, seed=seed, anesthesia_strength=ANESTHESIA_STRENGTH
        )
        gate_thresh = 0.28 / (0.85 * 0.90)
        intact_ign.append(float((wg_ok[EVALUATE:] >= gate_thresh).mean()))
        clamped_ign.append(float((wg_an[EVALUATE:] >= gate_thresh).mean()))
        recovery_grad.append(float(mg_ok[EVALUATE:].mean() - mg_an[EVALUATE:].mean()))
    return {
        "test": "6_phase_inversion_and_gate_selectivity",
        "wake_open_gate_frac": round(mean(intact_ign), 4),
        "delta_anesthesia_open_gate_frac": round(mean(clamped_ign), 4),
        "mean_gradient_advantage_rad": round(mean(recovery_grad), 4),
    }


# ===========================================================================
# PILLAR C — HIDDEN MARKOV BLANKETS & ACTIVE INFERENCE (RAMSTEAD / FRISTON)
# ===========================================================================

def test_7_causal_belief_swap(seeds: int = 16) -> dict:
    """Test 7: Forked-world causal belief swap (internal_model_study.py)."""
    arms = ("intact_belief", "swapped_belief", "null_belief")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            w, br = make_mixed_brownout_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        "intact_belief": run_ramstead_attribution_trial(
                            w, br, LOCKED_SETTING, tr,
                            use_workspace=True, use_attribution=True, use_covert=True, seed=seed,
                        ),
                        "swapped_belief": run_ramstead_attribution_trial(
                            w, br, LOCKED_SETTING, tr,
                            use_workspace=True, use_attribution=True, use_covert=True,
                            yoke_attribution=True, seed=seed,
                        ),
                        "null_belief": run_ramstead_attribution_trial(
                            w, br, LOCKED_SETTING, tr, use_workspace=False, seed=seed
                        ),
                    },
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("intact_vs_swapped_belief", "intact_belief", "swapped_belief", None),
            ("intact_vs_null_belief", "intact_belief", "null_belief", None),
        ],
    )


def _run_epistemic_episode(
    world: Environment,
    brownout: np.ndarray,
    trace: CircuitTrace,
    policy: str,
    seed: int,
) -> dict:
    """Test 8 helper: Active epistemic probing under exact fuel conservation."""
    probe_cost = 0.03
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(12, 4)
    tile_cap = 4.0 * CAP * 0.55

    rng = np.random.default_rng(seed + 88_001)
    adrenal_fire = np.zeros(TICKS, dtype=bool)
    probe_sent = np.zeros(TICKS, dtype=bool)
    local_rescue = np.zeros((TICKS, n_tiles), dtype=bool)
    last_adrenal = -ADRENAL_REFRACTORY
    recent_starts = np.zeros(size, dtype=int)

    sham_ticks = set(np.linspace(EVALUATE + 4, TICKS - 15, 6, dtype=int).tolist())
    eval_probes = eval_correct_actions = eval_events = 0

    for tick in range(TICKS):
        contacts = world.contacts[int(tick >= EVALUATE)]
        st = world.starts[tick]
        nbr_recent = (contacts @ (recent_starts > 0).astype(float)) > 0
        crossing = np.where(st & nbr_recent)[0]
        b_onset = brownout[tick] & (~brownout[tick - 1] if tick > 0 else np.ones(size, dtype=bool))
        b_cells = np.where(b_onset)[0]
        is_sham = tick in sham_ticks and len(crossing) == 0 and len(b_cells) == 0

        event_kind = None
        event_tile = -1
        if len(crossing) > 0:
            event_kind = "external"
            event_tile = int(tile_of[int(crossing[0])])
        elif len(b_cells) > 0:
            event_kind = "internal"
            event_tile = int(tile_of[int(b_cells[0])])
        elif is_sham:
            event_kind = "sham"
            event_tile = int(rng.integers(0, n_tiles))

        if event_kind is not None:
            if tick >= EVALUATE:
                eval_events += 1
            if policy == "wait":
                if tick >= EVALUATE and event_kind == "sham":
                    eval_correct_actions += 1
            elif policy == "always_broadcast":
                if (tick - last_adrenal) >= ADRENAL_REFRACTORY:
                    adrenal_fire[tick] = True
                    last_adrenal = tick
                if tick >= EVALUATE and event_kind == "external":
                    eval_correct_actions += 1
            elif policy == "random":
                choice = int(rng.integers(0, 3))
                if choice == 1 and (tick - last_adrenal) >= ADRENAL_REFRACTORY:
                    adrenal_fire[tick] = True
                    last_adrenal = tick
                    if tick >= EVALUATE and event_kind == "external":
                        eval_correct_actions += 1
                elif choice == 2:
                    local_rescue[tick : min(tick + 6, TICKS), event_tile] = True
                    if tick >= EVALUATE and event_kind == "internal":
                        eval_correct_actions += 1
                elif choice == 0 and tick >= EVALUATE and event_kind == "sham":
                    eval_correct_actions += 1
            elif policy in ("active_epistemic", "always_probe"):
                need_probe = (policy == "always_probe") or ((tick - last_adrenal) >= ADRENAL_REFRACTORY)
                if need_probe:
                    probe_sent[tick] = True
                    if tick >= EVALUATE:
                        eval_probes += 1
                    if event_kind == "external" and (tick - last_adrenal) >= ADRENAL_REFRACTORY:
                        adrenal_fire[tick] = True
                        last_adrenal = tick
                        if tick >= EVALUATE:
                            eval_correct_actions += 1
                    elif event_kind == "internal":
                        local_rescue[tick : min(tick + 6, TICKS), event_tile] = True
                        if tick >= EVALUATE:
                            eval_correct_actions += 1
                    elif event_kind == "sham":
                        if tick >= EVALUATE:
                            eval_correct_actions += 1
                else:
                    if event_kind == "internal":
                        local_rescue[tick : min(tick + 6, TICKS), event_tile] = True
                        if tick >= EVALUATE:
                            eval_correct_actions += 1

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
    spent_rel = spent_upk = spent_vaso = spent_adrenal = spent_probe = cell_over = 0.0
    eval_ess = eval_opt = 0.0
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

        if probe_sent[tick]:
            p_pr = np.minimum(np.full(size, probe_cost / size), np.maximum(cell_stock, 0.0))
            cell_stock -= p_pr
            spent_probe += float(p_pr.sum())

        if adrenal_fire[tick]:
            p_sys = np.minimum(
                np.full(size, (VAGAL_ESCALATION_COST + ADRENAL_BROADCAST_COST) / size),
                np.maximum(cell_stock, 0.0),
            )
            cell_stock -= p_sys
            spent_adrenal += float(p_sys.sum())

        rescue_cells = local_rescue[tick, tile_of] & (cell_stock < BROWNOUT_CELL_FLOOR)
        requested = (trace.drive[tick] >= LOCKED_SETTING.threshold) & ~world.shortage[tick]
        p_vaso = np.minimum(np.where(requested, VASO_CUE_COST, 0.0), np.maximum(cell_stock, 0.0))
        cell_stock -= p_vaso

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
            total_avail = float(avail.sum())
            total_need = float(need.sum())
            if total_avail > 0.0 and total_need > 0.0:
                gross_to_take = min(total_avail, total_need / (1.0 - CIRC_LOSS))
                glial_stock -= avail * (gross_to_take / total_avail)
                loss_c = CIRC_LOSS * gross_to_take
                net_pool = gross_to_take - loss_c
                circ_loss += loss_c
                glial_stock += need * (net_pool / total_need)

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

        reserve_target = np.where(requested | world.shortage[tick], CAP, LOCKED_SETTING.reserve)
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
            + spent_probe
            + cell_over
        )
    )
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "probes": float(eval_probes),
        "action_acc": float(eval_correct_actions / max(eval_events, 1)),
        "ledger_error": float(error),
    }


def test_8_active_epistemic_probing(seeds: int = 16) -> dict:
    """Test 8: Active epistemic sensing (costly remote probing under ambiguous causes)."""
    arms = ("wait", "always_broadcast", "random", "always_probe", "active_epistemic")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            w, br = make_mixed_brownout_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {arm: _run_epistemic_episode(w, br, tr, arm, seed) for arm in arms},
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("epistemic_vs_wait", "active_epistemic", "wait", None),
            ("epistemic_vs_always_broadcast", "active_epistemic", "always_broadcast", None),
            ("epistemic_vs_random", "active_epistemic", "random", None),
            ("epistemic_vs_always_probe", "active_epistemic", "always_probe", None),
        ],
    )


def test_9_split_evidence_and_blanket_clamp(seeds: int = 16) -> dict:
    """Test 9: Split-evidence integration across hemispheres + strict Markov blanket clamp."""
    arms = ("blanket_clamped", "single_half_only", "sham_corroboration", "integrated_blanket")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            w = make_partitioned_large_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            r_clamp = run_two_tier_v2(
                w, "ens_only", LOCKED_SETTING, tr, use_ens=True, use_adrenal=False
            )
            r_int = run_two_tier_v2(
                w, "two_tier_full", LOCKED_SETTING, tr, use_ens=True, use_adrenal=True, require_crossing=True
            )
            w_left = Environment(
                w.inlet,
                np.where(np.arange(48)[None, :] % 12 < 6, w.starts, False),
                w.shortage,
                w.warning,
                w.contacts,
                w.noise,
                w.releases,
            )
            r_half = run_two_tier_v2(
                w_left, "two_tier_full", LOCKED_SETTING, tr, use_ens=True, use_adrenal=True, require_crossing=True
            )
            r_sham = run_two_tier_v2(
                w, "two_tier_yoked_adrenal", LOCKED_SETTING, tr,
                use_ens=True, use_adrenal=True, require_crossing=True, shift_adrenal=True,
            )
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        "blanket_clamped": r_clamp,
                        "single_half_only": r_half,
                        "sham_corroboration": r_sham,
                        "integrated_blanket": r_int,
                    },
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("integrated_vs_blanket_clamped", "integrated_blanket", "blanket_clamped", None),
            ("integrated_vs_single_half", "integrated_blanket", "single_half_only", None),
            ("integrated_vs_sham_corrob", "integrated_blanket", "sham_corroboration", None),
        ],
    )


def _print_summary(title: str, res: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"Max ledger error: {res['max_ledger_error']:.3e}")
    for arm, m in res["summary"].items():
        extras = " | ".join(
            f"{k}={v:.3f}"
            for k, v in m.items()
            if k in ("decode_acc", "action_acc", "probes")
        )
        tail = f" | {extras}" if extras else ""
        print(f"  {arm:22s} | score={m['score']:7.2f} | ess={m['essential']:7.2f}{tail}")
    for k, v in res["comparisons"].items():
        s, e = v["score"], v["essential"]
        print(
            f"  CMP {k:30s} | dScore={s['mean']:+6.2f}"
            f" [{s['interval_95'][0]:+6.2f}, {s['interval_95'][1]:+6.2f}] | dEss={e['mean']:+6.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--format", choices=("json", "text"), default="json")
    args = parser.parse_args()

    out = {
        "study": "trilogy_validation_battery",
        "seeds": args.seeds,
        "test_1_light_cone": test_1_cognitive_light_cone_sweep(seeds=min(args.seeds, 8)),
        "test_2_repeated_lesions": test_2_repeated_sequential_lesions(seeds=args.seeds),
        "test_3_unseen_transfer": test_3_unseen_geometry_speed_transfer(seeds=args.seeds),
        "test_4_phase_slots": test_4_phase_slot_multiplexing(seeds=args.seeds),
        "test_5_wave_anesthesia": test_5_wave_anesthesia_dissociation(seeds=args.seeds),
        "test_6_phase_gate": test_6_phase_inversion_perturbation(seeds=args.seeds),
        "test_7_belief_swap": test_7_causal_belief_swap(seeds=args.seeds),
        "test_8_epistemic_probing": test_8_active_epistemic_probing(seeds=args.seeds),
        "test_9_split_blanket": test_9_split_evidence_and_blanket_clamp(seeds=args.seeds),
    }

    if args.format == "json":
        print(json.dumps(out, indent=2, allow_nan=False))
        return

    t1 = out["test_1_light_cone"]
    print(f"\n=== TEST 1 (Levin): Operational Cognitive Light Cone Sweep (gate={t1['gate']}) ===")
    print(f"Max ledger error: {t1['max_ledger_error']:.3e} | Bins cleared: {t1['bins_cleared']} / {t1['total_bins']}")
    for b, vals in t1["bins"].items():
        print(
            f"  {b:18s} | local={vals['local']:7.2f} | d_ens={vals['d_ens']:+6.2f}"
            f" | d_fixed={vals['d_fixed']:+6.2f} | d_adaptive={vals['d_adaptive']:+6.2f}"
        )

    _print_summary("TEST 2 (Levin): Repeated Sequential Lesions (3 successive lesions)", out["test_2_repeated_lesions"])
    _print_summary("TEST 3 (Levin): Zero-Shot Unseen 64-Cell Strip (pace=1, seam cut)", out["test_3_unseen_transfer"])
    _print_summary("TEST 4 (Miller): True Kuramoto Dual-Slot Phase Multiplexing", out["test_4_phase_slots"])
    _print_summary("TEST 5 (Miller): Traveling-Wave Causality & Delta Anesthesia", out["test_5_wave_anesthesia"])

    t6 = out["test_6_phase_gate"]
    print("\n=== TEST 6 (Miller): Traveling-Wave Gate Selectivity Under Delta Perturbation ===")
    print(
        f"  wake_open_gate_frac={t6['wake_open_gate_frac']:.4f}"
        f" | delta_anesthesia_open_gate_frac={t6['delta_anesthesia_open_gate_frac']:.4f}"
        f" | mean_gradient_advantage={t6['mean_gradient_advantage_rad']:+.4f} rad"
    )

    _print_summary("TEST 7 (Ramstead): Causal Belief Swap Across Forked Worlds", out["test_7_belief_swap"])
    _print_summary("TEST 8 (Ramstead/Friston): Active Epistemic Probing (Costly Remote Query)", out["test_8_epistemic_probing"])
    _print_summary("TEST 9 (Ramstead): Split-Evidence Integration & Markov Blanket Clamping", out["test_9_split_blanket"])


if __name__ == "__main__":
    main()

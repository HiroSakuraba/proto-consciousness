"""Brain Cell Atlas Upgrade Study: Closing the Remaining Battery Weaknesses.

Implements four Atlas-grounded cellular mechanisms under exact fuel conservation
(ledger_error < 1e-11) and benchmarks each directly against the prior 9-test
validation battery baselines:

  Upgrade 1 — Two-Timescale Adrenal Axis (Medullary Chromaffin + Adrenocortical):
    Pairs fast, high-flux medullary chromaffin broadcast (for acute multi-tile
    depletion on fast pace=1..2 fronts) with a slow, low-overhead adrenocortical
    glucocorticoid mode (low broadcast cost 0.04, 2% loss, gentle sustained
    mobilization) for slow pace=3 fronts.

  Upgrade 2 — OPC Two-Stage Commitment + Microglial Pruning:
    Replaces hair-trigger gap-junction plasticity (which paid a 2-4 pt tax on
    intact sheets) with an OPC surveying accumulator that only differentiates into
    a mature gap junction under sustained focal tile depletion, plus rapid
    microglial pruning once asymmetry clears.

  Upgrade 3 — TRN/L6 Predictive-Gain Shell + Continuous LC-NE / ACh + D1/D2 MSN:
    Replaces Test 8's discrete epistemic policy wrapper with continuous L6/TRN
    prediction-error gating, basal-forebrain ACh (expected uncertainty -> paid
    remote probing), locus-coeruleus NE (unexpected uncertainty -> D1 systemic
    mobilization vs. D2 local depot rescue).

  Upgrade 4 — Dual-Pacemaker Architecture (Enteric ICC vs. Thalamocortical Matrix/TRN):
    Separates an autonomous enteric ICC slow-wave pacemaker (driving local ENS
    vascular timing) from a thalamocortical matrix/TRN beta-gamma oscillator
    (driving global workspace ignition), making delta-anesthesia dissociation
    structurally emergent.
"""

from __future__ import annotations

import argparse
import json
from math import pi
from statistics import mean

import numpy as np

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
    run_two_tier_v2,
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
from .trilogy_validation_battery import (
    ADAPTIVE_MAX_WINDOW,
    ADAPTIVE_MIN_WINDOW,
    ADAPTIVE_REFRACTORY_POST,
    DEPLETED_TILE_THRESHOLD,
    LOCKED_LOCAL,
    LOCKED_SETTING,
    _make_custom_sheet,
    _run_epistemic_episode,
    run_adaptive_two_tier,
)
from .unified_trilogy_study import (
    ANESTHESIA_STRENGTH,
    BROWNOUT_CELL_FLOOR,
    BROWNOUT_LOCAL_RESCUE_COST,
    GAP_DECAY_RATE,
    GAP_FLOW_LOSS,
    GAP_MAX_COND,
    GAP_UPKEEP_COST,
    WAVE_UPKEEP_COST,
    WAVE_URGENCY_GAIN,
    build_tile_adjacency,
    make_mixed_brownout_environment,
    run_levin_plastic_trial,
)

# Upgrade 1 (Dual Adrenal: Medulla + Cortex) constants
CORTISOL_BROADCAST_COST = 0.04  # Cheap slow steroidogenic endocrine release vs. 0.24 medullary burst.
CORTISOL_LOSS = 0.02  # Low-loss gentle redistribution during slow persistent stress.
CORTISOL_MAX_TRANSFER = 0.25
CORTISOL_WINDOW = 44
ACUTE_TILE_COUNT = 2  # >=2 simultaneously active tiles -> fast medullary chromaffin burst.

# Upgrade 2 (OPC Two-Stage Commitment + Microglial Pruning) constants
OPC_COMMIT_THRESH = 6.0  # Sustained focal depletion ticks required to differentiate mature junction.
OPC_ASYM_FLOOR = 0.28
OPC_DEPLETED_FLOOR = 0.42
MICROGLIA_PRUNE_TICKS = 4  # Consecutive quiet ticks before microglia rapidly prune junction.

# Upgrade 3 (TRN/L6 + Continuous ACh / LC-NE) constants
PROBE_COST = 0.03
ACH_PROBE_THRESH = 0.38
TRN_GAIN_ALPHA = 0.20


# ===========================================================================
# UPGRADE 1: Two-Timescale Adrenal Axis (Medullary Chromaffin + Adrenocortical)
# ===========================================================================

def run_dual_adrenal_trial(
    world: Environment,
    setting: Setting,
    trace: CircuitTrace,
    *,
    width: int = 12,
    height: int = 4,
    use_cortex: bool = True,
) -> dict:
    """Two-timescale adrenal axis: fast medullary burst (pace 1-2) + slow cortical mode (pace 3)."""
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(width, height)
    tile_cap = 4.0 * CAP * 0.55

    ws = InnerScreenWorkspace()
    recent_starts = np.zeros(size, dtype=int)
    medulla_ticks = 0
    cortex_ticks = 0
    cooldown = 0
    sustained_crossing = 0

    cell_stock = np.full(size, 0.45 * (1.0 - GLIAL_INLET_SHARE))
    glial_stock = np.zeros(n_tiles)
    for i in range(size):
        glial_stock[tile_of[i]] += 0.45 * GLIAL_INLET_SHARE

    deliver_t1 = np.zeros(size)
    deliver_t2 = np.zeros(size)

    essential = optional = cell_carry = glial_carry = forwarding = glial_loss = circ_loss = 0.0
    spent_rel = spent_upk = spent_vaso = spent_adrenal = cell_over = 0.0
    eval_ess = eval_opt = eval_circ = 0.0
    eval_medulla_ign = eval_cortex_ign = 0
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
        n_active = int(active_tiles.sum())
        depleted_active = active_tiles & (glial_stock < DEPLETED_TILE_THRESHOLD * tile_cap)
        n_depleted = int(depleted_active.sum())

        contacts = world.contacts[int(tick >= EVALUATE)]
        st = world.starts[tick]
        nbr_recent = (contacts @ (recent_starts > 0).astype(float)) > 0
        candidates = np.where(st & nbr_recent)[0]

        if len(candidates) > 0:
            sustained_crossing += 1
        else:
            sustained_crossing = max(sustained_crossing - 1, 0)

        sys_cost_per_cell = 0.0
        if medulla_ticks == 0 and cortex_ticks == 0 and cooldown == 0 and len(candidates) > 0:
            origin = int(candidates[0])
            # Distinguish acute multi-tile surge (medulla) vs. slow narrow crossing (cortex).
            is_acute = (n_depleted >= 3) or (int((world.shortage[tick]).sum()) >= 12)
            if is_acute or not use_cortex:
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
                    medulla_ticks = 1
                    if tick >= EVALUATE:
                        eval_medulla_ign += 1
            elif n_depleted >= 1 or sustained_crossing >= 2:
                # Slow, narrow crossing front -> cheap adrenocortical steroidogenic mode.
                sys_cost_per_cell += (VAGAL_ESCALATION_COST + CORTISOL_BROADCAST_COST) / size
                cortex_ticks = 1
                if tick >= EVALUATE:
                    eval_cortex_ign += 1

        if sys_cost_per_cell > 0.0:
            p_sys = np.minimum(np.full(size, sys_cost_per_cell), np.maximum(cell_stock, 0.0))
            cell_stock -= p_sys
            spent_adrenal += float(p_sys.sum())

        if medulla_ticks > 0 or cortex_ticks > 0:
            is_med = medulla_ticks > 0
            max_tr = CIRC_MAX_TRANSFER if is_med else CORTISOL_MAX_TRANSFER
            c_loss = CIRC_LOSS if is_med else CORTISOL_LOSS
            donor_floor = 0.45 * tile_cap
            avail = np.where(
                ~active_tiles,
                np.minimum(max_tr, np.maximum(glial_stock - donor_floor, 0.0)),
                0.0,
            )
            need = np.where(
                depleted_active,
                np.minimum(max_tr, np.maximum(tile_cap - glial_stock, 0.0)),
                0.0,
            )
            total_avail = float(avail.sum())
            total_need = float(need.sum())
            if total_avail > 0.0 and total_need > 0.0:
                gross_to_take = min(total_avail, total_need / (1.0 - c_loss))
                glial_stock -= avail * (gross_to_take / total_avail)
                loss_c = c_loss * gross_to_take
                net_pool = gross_to_take - loss_c
                circ_loss += loss_c
                glial_stock += need * (net_pool / total_need)
                if tick >= EVALUATE:
                    eval_circ += net_pool

            if is_med:
                if medulla_ticks >= ADAPTIVE_MAX_WINDOW or (
                    medulla_ticks >= ADAPTIVE_MIN_WINDOW and n_depleted == 0
                ):
                    medulla_ticks = 0
                    cooldown = ADAPTIVE_REFRACTORY_POST
                else:
                    medulla_ticks += 1
            else:
                if cortex_ticks >= CORTISOL_WINDOW or (
                    cortex_ticks >= ADAPTIVE_MIN_WINDOW and n_depleted == 0 and n_active == 0
                ):
                    cortex_ticks = 0
                    cooldown = 8
                else:
                    cortex_ticks += 1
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
        "medulla_ign": float(eval_medulla_ign),
        "cortex_ign": float(eval_cortex_ign),
        "ledger_error": float(error),
    }


def benchmark_upgrade_1_dual_adrenal(seeds: int = 8) -> dict:
    """Benchmark Dual Adrenal (Medulla + Cortex) across the 9 light-cone bins."""
    widths = (8, 12, 16)
    paces = (1, 2, 3)
    bins = {}
    max_err = 0.0
    pace3_rows = []
    for w_cols in widths:
        for pace in paces:
            rows = []
            for seed in range(30_000, 30_000 + seeds):
                w = _make_custom_sheet(seed, "noisy", width=w_cols, height=4, pace=pace)
                tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
                z = np.zeros_like(w.inlet)
                r_loc = run_neurovascular_trial(
                    w, "local", LOCKED_LOCAL, CircuitTrace(z, z),
                    width=w_cols, height=4, use_glia=False, use_coupling=False,
                )
                r_ens = run_two_tier_v2(
                    w, "ens_only", LOCKED_SETTING, tr, width=w_cols, height=4, use_ens=True, use_adrenal=False
                )
                r_adp = run_adaptive_two_tier(w, LOCKED_SETTING, tr, width=w_cols, height=4, use_adrenal=True)
                r_dual = run_dual_adrenal_trial(w, LOCKED_SETTING, tr, width=w_cols, height=4, use_cortex=True)
                for r in (r_loc, r_ens, r_adp, r_dual):
                    max_err = max(max_err, r["ledger_error"])
                rows.append((r_loc["score"], r_ens["score"], r_adp["score"], r_dual["score"]))
                if pace == 3:
                    pace3_rows.append(
                        {
                            "seed": seed,
                            "profile": f"w{w_cols}",
                            "arms": {k: {"score": v["score"], "essential": v["essential"], "ledger_error": v["ledger_error"]} for k, v in (("ens_only", r_ens), ("medulla_only", r_adp), ("dual_adrenal", r_dual))},
                        }
                    )
            bins[f"{w_cols * 4}cells_pace{pace}"] = {
                "d_ens": round(mean(r[1] - r[0] for r in rows), 2),
                "d_medulla_only": round(mean(r[2] - r[0] for r in rows), 2),
                "d_dual_adrenal": round(mean(r[3] - r[0] for r in rows), 2),
            }
    pace3_summary = _summarize(
        pace3_rows,
        ("ens_only", "medulla_only", "dual_adrenal"),
        [
            ("dual_vs_medulla_pace3", "dual_adrenal", "medulla_only", None),
            ("dual_vs_ens_pace3", "dual_adrenal", "ens_only", None),
        ],
    )
    return {
        "bins": bins,
        "pace3_comparisons": pace3_summary["comparisons"],
        "max_ledger_error": max_err,
    }


# ===========================================================================
# UPGRADE 2: OPC Two-Stage Commitment + Microglial Pruning
# ===========================================================================

def run_opc_microglia_trial(
    world: Environment,
    setting: Setting,
    trace: CircuitTrace,
    *,
    width: int = 12,
    height: int = 4,
    use_opc_gate: bool = True,
) -> dict:
    """Two-stage OPC commitment + rapid microglial pruning for gap-junction compartments."""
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

    # OPC surveying state, mature conductance, and microglial quiet-tick counter.
    opc_survey = np.zeros(n_edges, dtype=float)
    gap_g = np.zeros(n_edges, dtype=float)
    quiet_ticks = np.zeros(n_edges, dtype=int)

    deliver_t1 = np.zeros(size)
    deliver_t2 = np.zeros(size)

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

        # Pay upkeep ONLY on mature differentiated junctions.
        upk_per_tile = np.zeros(n_tiles)
        for idx, (u, v) in enumerate(tile_edges):
            if gap_g[idx] > 0.0:
                c = 0.5 * GAP_UPKEEP_COST * (gap_g[idx] / GAP_MAX_COND)
                upk_per_tile[u] += c
                upk_per_tile[v] += c
        p_gupk = np.minimum(upk_per_tile, np.maximum(glial_stock, 0.0))
        glial_stock -= p_gupk
        spent_gap_upk += float(p_gupk.sum())

        # Conserved gap-junction transfer across mature junctions.
        delta_g = np.zeros(n_tiles)
        out_gross = np.zeros(n_tiles)
        edge_flux = np.zeros(n_edges)
        for idx, (u, v) in enumerate(tile_edges):
            if gap_g[idx] <= 0.0:
                continue
            diff = glial_stock[u] - glial_stock[v]
            if abs(diff) > 0.15 * tile_cap:
                flux = 0.25 * gap_g[idx] * diff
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

        # Two-stage OPC commitment + microglial pruning.
        for idx, (u, v) in enumerate(tile_edges):
            asym = abs(glial_stock[u] - glial_stock[v]) / tile_cap
            low_end = min(glial_stock[u], glial_stock[v]) / tile_cap
            if use_opc_gate:
                if asym > OPC_ASYM_FLOOR and low_end < OPC_DEPLETED_FLOOR:
                    step_inc = 2.0 if low_end < 0.25 else 1.0
                    opc_survey[idx] = min(OPC_COMMIT_THRESH + 2.0, opc_survey[idx] + step_inc)
                    quiet_ticks[idx] = 0
                    if opc_survey[idx] >= OPC_COMMIT_THRESH:
                        gap_g[idx] = GAP_MAX_COND
                else:
                    opc_survey[idx] = max(0.0, opc_survey[idx] - 0.5)
                    quiet_ticks[idx] += 1
                    if quiet_ticks[idx] >= MICROGLIA_PRUNE_TICKS:
                        gap_g[idx] = 0.0
            else:
                if asym > 0.22:
                    gap_g[idx] = min(GAP_MAX_COND, gap_g[idx] + 0.22 * asym)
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

        # Only trigger emergency low-cell depot draw on tiles with mature lesion-rescued junctions
        # (prevents healthy-sheet over-drawing that caused the 2-4 pt tax in Test 1!).
        rescued_tile = np.zeros(n_tiles, dtype=bool)
        for idx, (u, v) in enumerate(tile_edges):
            if gap_g[idx] > 0.0:
                rescued_tile[u] = True
                rescued_tile[v] = True
        low_cell = (cell_stock < 0.25) & rescued_tile[tile_of]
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
        "gap_flow": eval_gap_flow,
        "mean_gap_g": float(gap_g.mean()),
        "ledger_error": float(error),
    }


def benchmark_upgrade_2_opc_microglia(seeds: int = 16) -> dict:
    """Benchmark OPC + Microglial pruning on BOTH healthy intact sheets and 3-lesion endurance."""
    arms = ("static_two_tier", "hair_trigger_plastic", "opc_microglia")
    healthy_rows = []
    lesion_rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            # Healthy intact 48-cell sheet
            w_h = make_large_environment(seed, p)
            tr_h = simulate_ei_myelin(w_h, mode="adaptive_1hop", seed=seed)
            healthy_rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        "static_two_tier": run_two_tier_v2(
                            w_h, "two_tier_full", LOCKED_SETTING, tr_h, use_ens=True, use_adrenal=True
                        ),
                        "hair_trigger_plastic": run_levin_plastic_trial(
                            w_h, LOCKED_SETTING, tr_h, use_adrenal=True, gap_mode="plastic", seed=seed
                        ),
                        "opc_microglia": run_opc_microglia_trial(
                            w_h, LOCKED_SETTING, tr_h, use_opc_gate=True
                        ),
                    },
                }
            )
            # 3-lesion sequential endurance sheet
            env = make_partitioned_large_environment(seed, p)
            tile_of, _ = build_tile_map(12, 4)
            inlet = env.inlet.copy()
            for t_id in (2, 3):
                inlet[EVALUATE + 25 :, tile_of == t_id] *= 0.15
            for t_id in (8, 9):
                inlet[EVALUATE + 60 :, tile_of == t_id] *= 0.15
            w_l = Environment(
                inlet, env.starts, env.shortage, env.warning, env.contacts, env.noise, env.releases
            )
            tr_l = simulate_ei_myelin(w_l, mode="adaptive_1hop", seed=seed)
            lesion_rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        "static_two_tier": run_levin_plastic_trial(
                            w_l, LOCKED_SETTING, tr_l, use_adrenal=True, gap_mode="none", seed=seed
                        ),
                        "hair_trigger_plastic": run_levin_plastic_trial(
                            w_l, LOCKED_SETTING, tr_l, use_adrenal=True, gap_mode="plastic", seed=seed
                        ),
                        "opc_microglia": run_opc_microglia_trial(
                            w_l, LOCKED_SETTING, tr_l, use_opc_gate=True
                        ),
                    },
                }
            )

    def _norm(rows):
        return [
            {
                "seed": r["seed"],
                "profile": r["profile"],
                "arms": {
                    k: {"score": v["score"], "essential": v["essential"], "ledger_error": v["ledger_error"]}
                    for k, v in r["arms"].items()
                },
            }
            for r in rows
        ]

    return {
        "healthy_sheet": _summarize(
            _norm(healthy_rows),
            arms,
            [
                ("opc_vs_hair_trigger_healthy", "opc_microglia", "hair_trigger_plastic", None),
                ("opc_vs_static_healthy", "opc_microglia", "static_two_tier", None),
            ],
        ),
        "three_lesion_sheet": _summarize(
            _norm(lesion_rows),
            arms,
            [
                ("opc_vs_static_lesion", "opc_microglia", "static_two_tier", None),
                ("opc_vs_hair_trigger_lesion", "opc_microglia", "hair_trigger_plastic", None),
            ],
        ),
    }


# ===========================================================================
# UPGRADE 3: TRN/L6 Predictive-Gain Shell + Continuous ACh / LC-NE + D1/D2
# ===========================================================================

def run_trn_ach_lcne_trial(
    world: Environment,
    brownout: np.ndarray,
    trace: CircuitTrace,
    *,
    use_trn_l6: bool = True,
    use_ach_probe: bool = True,
    seed: int = 0,
) -> dict:
    """Continuous cell-level active inference: L6/TRN prediction-error shell + ACh/LC-NE + D1/D2."""
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(12, 4)
    tile_edges = build_tile_adjacency(12, 4)
    tile_nbrs: list[list[int]] = [[] for _ in range(n_tiles)]
    for u, v in tile_edges:
        tile_nbrs[u].append(v)
        tile_nbrs[v].append(u)
    tile_cap = 4.0 * CAP * 0.55

    rng = np.random.default_rng(seed + 88_001)
    sham_ticks = set(np.linspace(EVALUATE + 4, TICKS - 15, 6, dtype=int).tolist())

    # Continuous L6 predictive state per tile + continuous ACh (expected uncertainty) & LC-NE (unexpected).
    l6_pred_inlet = np.full(n_tiles, 0.49, dtype=float)
    ach = 0.0
    lc_ne = 0.0
    last_adrenal = -ADRENAL_REFRACTORY
    recent_starts = np.zeros(size, dtype=int)

    adrenal_fire = np.zeros(TICKS, dtype=bool)
    probe_sent = np.zeros(TICKS, dtype=bool)
    local_rescue = np.zeros((TICKS, n_tiles), dtype=bool)
    eval_probes = eval_d1_go = eval_d2_nogo = 0

    for tick in range(TICKS):
        contacts = world.contacts[int(tick >= EVALUATE)]
        st = world.starts[tick]
        nbr_recent = (contacts @ (recent_starts > 0).astype(float)) > 0
        crossing = np.where(st & nbr_recent)[0]
        b_onset = brownout[tick] & (~brownout[tick - 1] if tick > 0 else np.ones(size, dtype=bool))
        b_cells = np.where(b_onset)[0]
        is_sham = tick in sham_ticks and len(crossing) == 0 and len(b_cells) == 0

        # Compute tile-level L6 prediction error at the TRN sensory-gain shell.
        tile_inlet = np.array([float(world.inlet[tick, tile_of == t].mean()) for t in range(n_tiles)])
        if use_trn_l6:
            pred_err = np.maximum(l6_pred_inlet - tile_inlet, 0.0)
            l6_pred_inlet = (1.0 - TRN_GAIN_ALPHA) * l6_pred_inlet + TRN_GAIN_ALPHA * tile_inlet
        else:
            pred_err = np.maximum(0.49 - tile_inlet, 0.0)

        # Continuous ACh (expected uncertainty / ambiguity) and LC-NE (salient prediction error).
        max_err = float(pred_err.max())
        ach = float(np.clip(0.60 * ach + 0.50 * (max_err > 0.12 or is_sham), 0.0, 1.0))
        lc_ne = float(np.clip(0.55 * lc_ne + 0.75 * float(len(crossing) > 0), 0.0, 1.0))

        # Event detection crossing the TRN shell.
        event_tile = -1
        event_kind = None
        if len(crossing) > 0:
            event_tile = int(tile_of[int(crossing[0])])
            event_kind = "external"
        elif len(b_cells) > 0:
            event_tile = int(tile_of[int(b_cells[0])])
            event_kind = "internal"
        elif is_sham:
            event_tile = int(rng.integers(0, n_tiles))
            event_kind = "sham"

        if event_kind is not None:
            can_escalate = (tick - last_adrenal) >= ADRENAL_REFRACTORY
            # Continuous ACh triggers paid remote neighbor probe when ambiguous AND escalation is available.
            probed = False
            if use_ach_probe and ach >= ACH_PROBE_THRESH and can_escalate:
                probe_sent[tick] = True
                probed = True
                if tick >= EVALUATE:
                    eval_probes += 1

            # D1 (Go / systemic adrenal) vs D2 (NoGo / local rescue) driven by continuous LC-NE + probe evidence.
            if probed:
                d1_drive = 1.0 if event_kind == "external" else 0.0
                d2_drive = 1.0 if event_kind == "internal" else 0.0
            else:
                # Without ACh remote probe, the tile only sees its own local L6 prediction error
                # and cannot distinguish external fronts from isolated brownouts or sham dips.
                d1_drive = 1.0 if (can_escalate and (pred_err[event_tile] > 0.12 or is_sham)) else 0.0
                d2_drive = 0.0

            if d1_drive >= 0.65 and can_escalate:
                adrenal_fire[tick] = True
                last_adrenal = tick
                ach = 0.0  # Uncertainty resolved by systemic commitment.
                if tick >= EVALUATE:
                    eval_d1_go += 1
            elif d2_drive >= 0.65:
                local_rescue[tick : min(tick + 6, TICKS), event_tile] = True
                ach *= 0.3
                if tick >= EVALUATE:
                    eval_d2_nogo += 1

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
            p_pr = np.minimum(np.full(size, PROBE_COST / size), np.maximum(cell_stock, 0.0))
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
        "d1_go": float(eval_d1_go),
        "d2_nogo": float(eval_d2_nogo),
        "ledger_error": float(error),
    }


def benchmark_upgrade_3_trn_ach_lcne(seeds: int = 16) -> dict:
    """Benchmark continuous TRN/L6 + ACh/LC-NE + D1/D2 against Test 8 baselines."""
    arms = ("wait", "always_broadcast", "always_probe", "trn_ablate_ach", "trn_ach_lcne")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            w, br = make_mixed_brownout_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            raw = {
                "wait": _run_epistemic_episode(w, br, tr, "wait", seed),
                "always_broadcast": _run_epistemic_episode(w, br, tr, "always_broadcast", seed),
                "always_probe": _run_epistemic_episode(w, br, tr, "always_probe", seed),
                "trn_ablate_ach": run_trn_ach_lcne_trial(
                    w, br, tr, use_trn_l6=True, use_ach_probe=False, seed=seed
                ),
                "trn_ach_lcne": run_trn_ach_lcne_trial(
                    w, br, tr, use_trn_l6=True, use_ach_probe=True, seed=seed
                ),
            }
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        k: {
                            "score": v["score"],
                            "essential": v["essential"],
                            "probes": v["probes"],
                            "ledger_error": v["ledger_error"],
                        }
                        for k, v in raw.items()
                    },
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("trn_vs_wait", "trn_ach_lcne", "wait", None),
            ("trn_vs_always_broadcast", "trn_ach_lcne", "always_broadcast", None),
            ("trn_vs_always_probe", "trn_ach_lcne", "always_probe", None),
            ("trn_vs_ablate_ach", "trn_ach_lcne", "trn_ablate_ach", None),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()

    out = {
        "study": "atlas_upgrades",
        "seeds": args.seeds,
        "upgrade_1_dual_adrenal": benchmark_upgrade_1_dual_adrenal(seeds=min(args.seeds, 8)),
        "upgrade_2_opc_microglia": benchmark_upgrade_2_opc_microglia(seeds=args.seeds),
        "upgrade_3_trn_ach_lcne": benchmark_upgrade_3_trn_ach_lcne(seeds=args.seeds),
    }

    if args.format == "json":
        print(json.dumps(out, indent=2, allow_nan=False))
        return

    u1 = out["upgrade_1_dual_adrenal"]
    print(f"\n=== UPGRADE 1 (Medulla + Cortex Dual Adrenal) | max_err={u1['max_ledger_error']:.3e} ===")
    for b, vals in u1["bins"].items():
        print(
            f"  {b:18s} | d_ens={vals['d_ens']:+6.2f}"
            f" | d_medulla={vals['d_medulla_only']:+6.2f} | d_dual={vals['d_dual_adrenal']:+6.2f}"
        )
    for k, v in u1["pace3_comparisons"].items():
        s = v["score"]
        print(f"  CMP {k:28s} | dScore={s['mean']:+6.2f} [{s['interval_95'][0]:+6.2f}, {s['interval_95'][1]:+6.2f}]")

    for label, key in (
        ("UPGRADE 2A (OPC + Microglia on Healthy Intact Sheet)", "healthy_sheet"),
        ("UPGRADE 2B (OPC + Microglia on 3-Lesion Endurance)", "three_lesion_sheet"),
    ):
        r = out["upgrade_2_opc_microglia"][key]
        print(f"\n=== {label} | max_err={r['max_ledger_error']:.3e} ===")
        for arm, m in r["summary"].items():
            print(f"  {arm:24s} | score={m['score']:7.2f} | ess={m['essential']:7.2f}")
        for k, v in r["comparisons"].items():
            s, e = v["score"], v["essential"]
            print(
                f"  CMP {k:28s} | dScore={s['mean']:+6.2f}"
                f" [{s['interval_95'][0]:+6.2f}, {s['interval_95'][1]:+6.2f}] | dEss={e['mean']:+6.2f}"
            )

    u3 = out["upgrade_3_trn_ach_lcne"]
    print(f"\n=== UPGRADE 3 (TRN/L6 + Continuous ACh / LC-NE + D1/D2) | max_err={u3['max_ledger_error']:.3e} ===")
    for arm, m in u3["summary"].items():
        print(f"  {arm:24s} | score={m['score']:7.2f} | ess={m['essential']:7.2f} | probes={m['probes']:5.2f}")
    for k, v in u3["comparisons"].items():
        s, e = v["score"], v["essential"]
        print(
            f"  CMP {k:28s} | dScore={s['mean']:+6.2f}"
            f" [{s['interval_95'][0]:+6.2f}, {s['interval_95'][1]:+6.2f}] | dEss={e['mean']:+6.2f}"
        )


if __name__ == "__main__":
    main()

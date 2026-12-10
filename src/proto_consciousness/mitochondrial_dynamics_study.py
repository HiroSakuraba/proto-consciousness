"""Mitochondrial Dynamics Study: Miro Ca2+-Anchored Motility & Astrocytic TNT Rescue.

Models functional mitochondrial capacity M_i(t) as a conserved organelle pool
alongside the conserved fuel ledger (fuel_ledger_error < 1e-11, mito_ledger_error < 1e-11):

  1. Mitochondrial ATP-conversion bottleneck:
     A cell's usable ATP conversion per tick is bounded by its functional
     mitochondrial capacity:
       max_atp_i = ESSENTIAL * min(1.25, 0.20 + 0.80 * cell_mito[i]).
     When ischemia/stress damages cell_mito[i], raw fuel alone cannot restore
     essential service unless functional mitochondria are migrated or replaced.

  2. Miro / KIF5 Ca2+-anchored neuronal migration:
     Healthy cells with surplus mitochondria (cell_mito > 0.85) pay a small
     microtubule transport fuel cost (MITO_MOVE_COST) to export mitochondria to
     stressed/warned neighbors (high Ca2+ proxy). Once a cell is stressed or
     warned, Miro EF-hands uncouple the motor and anchor mitochondria on-site.

  3. Astrocytic Tunneling Nanotube (TNT) organelle transfer:
     Astrocytic 2x2 tiles hold a reserve of functional glial mitochondria. Under
     focal ischemic damage (cell_mito < 0.60), adjacent/local astrocyte tiles
     pay TNT_FUEL_COST to transfer functional mitochondria directly into
     compromised cells—bridging even severed neuronal seams.
"""

from __future__ import annotations

import argparse
import json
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
    simulate_ei_myelin,
)
from .bioenergetic_tissue import TissueEnergetics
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
from .unified_trilogy_study import build_tile_adjacency

LOCKED_SETTING = Setting(0.14, 0.05)

MITO_INIT_CELL = 1.0
MITO_INIT_GLIA = 1.20  # Per 2x2 astrocyte tile (~0.30/cell reserve).
MITO_MOVE_COST = 0.008  # Fuel cost per unit mitochondrial capacity transported on microtubules.
TNT_FUEL_COST = 0.015  # Fuel cost per unit mitochondrial capacity transferred via astrocytic TNT.
MITO_MAX_STEP = 0.14  # Max mitochondrial capacity moved per link/TNT per tick.
ISCHEMIA_TICK = EVALUATE + 10
ISCHEMIC_TILES = (2, 3, 8, 9)  # Two central columns straddling the 4/4 severed seam.
ISCHEMIA_MITO_LOSS = 0.72  # 72% acute mitochondrial loss in ischemic zone.


def run_mitochondrial_trial(
    world: Environment,
    setting: Setting,
    trace: CircuitTrace,
    *,
    width: int = 12,
    height: int = 4,
    use_miro: bool = True,
    use_tnt: bool = True,
    uniform_diff: bool = False,
    yoked_routing: bool = False,
    ischemia: bool = True,
    seed: int = 0,
    physiology: str = "bioenergetic",
) -> dict:
    """Conserved-fuel + conserved-organelle simulation of Miro motility & astrocytic TNT rescue.

    physiology="bioenergetic" serves ATP from tables of the calibrated MitoCell model: a cell's
    mitochondrial mass sets its oxidative capacity, shortfalls fall back on glycolysis, and every
    cell pays proton-leak fuel. physiology="linear" keeps the original ceiling
    ESSENTIAL * min(1.25, 0.20 + 0.80 * cell_mito) with 1:1 fuel-to-service conversion.
    """
    if physiology not in ("bioenergetic", "linear"):
        raise ValueError("physiology must be 'bioenergetic' or 'linear'")
    tissue = TissueEnergetics(ESSENTIAL, OPTIONAL) if physiology == "bioenergetic" else None
    burned = 0.0
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(width, height)
    tile_edges = build_tile_adjacency(width, height)
    tile_nbrs: list[list[int]] = [[] for _ in range(n_tiles)]
    for u, v in tile_edges:
        tile_nbrs[u].append(v)
        tile_nbrs[v].append(u)
    tile_cap = 4.0 * CAP * 0.55

    # Causal two-tier InnerScreenWorkspace adrenal gating.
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

    # Conserved organelle pools.
    cell_mito = np.full(size, MITO_INIT_CELL, dtype=float)
    glial_mito = np.full(n_tiles, MITO_INIT_GLIA, dtype=float)
    init_mito_total = float(cell_mito.sum() + glial_mito.sum())
    mito_damaged = 0.0

    rng = np.random.default_rng(seed + 99_001)
    yoke_perm = rng.permutation(size)

    deliver_t1 = np.zeros(size)
    deliver_t2 = np.zeros(size)

    essential = optional = cell_carry = glial_carry = forwarding = glial_loss = circ_loss = 0.0
    spent_rel = spent_upk = spent_vaso = spent_adrenal = spent_mito_move = spent_tnt = cell_over = 0.0
    eval_ess = eval_opt = eval_miro_moved = eval_tnt_moved = 0.0
    stock_at_eval = 0.0
    release_cost = world.releases * RELEASE_COST

    ischemic_cells = np.isin(tile_of, ISCHEMIC_TILES)

    for tick in range(TICKS):
        if tick == EVALUATE:
            stock_at_eval = float(
                cell_stock.sum() + glial_stock.sum() + deliver_t1.sum() + deliver_t2.sum()
            )

        # Acute ischemic mitochondrial hit at ISCHEMIA_TICK (tracked in mito_damaged).
        if ischemia and tick == ISCHEMIA_TICK:
            lost = cell_mito * np.where(ischemic_cells, ISCHEMIA_MITO_LOSS, 0.0)
            cell_mito -= lost
            mito_damaged += float(lost.sum())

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

        contacts = world.contacts[int(tick >= EVALUATE)]

        # ------------------------------------------------------------------
        # 1. Miro / KIF5 Ca2+-anchored neuronal mitochondrial migration
        # ------------------------------------------------------------------
        if use_miro or uniform_diff:
            # High Ca2+ / metabolic demand anchors mitochondria (Miro EF-hand stops motor).
            high_ca = world.shortage[tick] | requested | (cell_mito < 0.70)
            if uniform_diff:
                # Unanchored Brownian gradient: moves down cell_mito gradient regardless of Ca2+.
                diff_m = np.maximum(cell_mito[:, None] - cell_mito[None, :], 0.0)
                want_m = contacts * 0.05 * np.where(diff_m > 0.05, np.minimum(diff_m, MITO_MAX_STEP), 0.0)
            else:
                # Miro rule: healthy un-anchored donors (not high_ca, cell_mito > 0.85) export
                # to needy neighbors (cell_mito < 0.85 or high_ca); anchored cells stay put!
                donor_ok = (~high_ca) & (cell_mito > 0.85)
                need_m = np.maximum(1.0 - cell_mito, 0.0) + 0.15 * (world.shortage[tick] | requested).astype(float)
                raw_m = (
                    contacts
                    * donor_ok[:, None]
                    * np.maximum(need_m[None, :] - need_m[:, None], 0.0)
                    * 0.25
                )
                want_m = np.minimum(raw_m, MITO_MAX_STEP)

            # Bound by donor surplus above 0.75 and donor fuel to pay MITO_MOVE_COST.
            row_sum = want_m.sum(axis=1)
            max_by_mito = np.maximum(cell_mito - 0.75, 0.0)
            max_by_fuel = np.maximum(cell_stock, 0.0) / MITO_MOVE_COST
            cap_out = np.minimum(max_by_mito, max_by_fuel)
            scale_m = np.where(row_sum > 1e-12, np.minimum(1.0, cap_out / np.maximum(row_sum, 1e-12)), 0.0)
            moved_m = want_m * scale_m[:, None]
            if yoked_routing:
                # Same total exported per donor, routed to shuffled recipients.
                total_exported = float(moved_m.sum())
                if total_exported > 0.0:
                    cell_mito -= moved_m.sum(axis=1)
                    recv = moved_m.sum(axis=0)[yoke_perm]
                    cell_mito += recv
                    cost_m = moved_m.sum(axis=1) * MITO_MOVE_COST
                    cell_stock -= cost_m
                    spent_mito_move += float(cost_m.sum())
                    if tick >= EVALUATE:
                        eval_miro_moved += total_exported
            else:
                if moved_m.sum() > 0.0:
                    cell_mito += moved_m.sum(axis=0) - moved_m.sum(axis=1)
                    cost_m = moved_m.sum(axis=1) * MITO_MOVE_COST
                    cell_stock -= cost_m
                    spent_mito_move += float(cost_m.sum())
                    if tick >= EVALUATE:
                        eval_miro_moved += float(moved_m.sum())

        # ------------------------------------------------------------------
        # 2. Astrocytic Tunneling Nanotube (TNT) organelle transfer
        # ------------------------------------------------------------------
        if use_tnt or uniform_diff:
            # Each cell can receive mitochondria from its own astrocyte tile or adjacent tiles
            # (TNTs cross severed neuronal seams!).
            for i in range(size):
                target_i = int(yoke_perm[i]) if yoked_routing else i
                if uniform_diff:
                    # Unguided TNT: blind transfer to any cell below 1.15 (wastes glial mito on healthy cells).
                    deficit = max(1.15 - cell_mito[target_i], 0.0)
                else:
                    # Targeted TNT: astrocytes only form TNTs to distressed cells (cell_mito < 0.90).
                    deficit = max(0.95 - cell_mito[target_i], 0.0) if cell_mito[target_i] < 0.90 else 0.0
                if deficit <= 0.02:
                    continue
                t_home = int(tile_of[target_i])
                cand_tiles = [t_home] + tile_nbrs[t_home]
                best_t = max(cand_tiles, key=lambda t: glial_mito[t])
                avail_gm = max(glial_mito[best_t] - 0.15, 0.0)
                avail_fuel = max(glial_stock[best_t], 0.0) / TNT_FUEL_COST
                amt = min(deficit * 0.35, MITO_MAX_STEP, avail_gm, avail_fuel)
                if amt > 1e-9:
                    glial_mito[best_t] -= amt
                    cell_mito[target_i] += amt
                    f_cost = amt * TNT_FUEL_COST
                    glial_stock[best_t] -= f_cost
                    spent_tnt += f_cost
                    if tick >= EVALUATE:
                        eval_tnt_moved += amt

        # ------------------------------------------------------------------
        # 3. Systemic adrenal circulatory mobilization & local vascular surge
        # ------------------------------------------------------------------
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

        # ------------------------------------------------------------------
        # 4. Mitochondrial ATP conversion ceiling & conserved fuel accounting
        # ------------------------------------------------------------------
        reserve_target = np.where(requested | world.shortage[tick], CAP, setting.reserve)
        flow = contacts * 0.06 * np.maximum(cell_stock[:, None] - cell_stock[None, :], 0.0)
        cell_stock += (1.0 - FLOW_LOSS) * flow.sum(axis=0) - flow.sum(axis=1)

        if tissue is None:
            # Original linear ceiling: functional mitochondria gate fuel-to-ATP conversion 1:1.
            mito_eff = np.minimum(1.25, 0.20 + 0.80 * cell_mito)
            ess_cap = ESSENTIAL * mito_eff
            served = np.minimum(ess_cap, cell_stock)
            cell_stock -= served
            work = np.minimum(OPTIONAL * mito_eff, np.maximum(cell_stock - reserve_target, 0.0))
            cell_stock -= work
            burned += float(served.sum() + work.sum())
        else:
            out = tissue.serve(cell_mito, cell_stock, reserve_target)
            served, work = out["essential"], out["optional"]
            fuel_used = out["fuel_essential"] + out["fuel_optional"]
            cell_stock -= fuel_used
            burned += float(fuel_used.sum())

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
    fuel_error = abs(
        world.inlet.sum()
        + 0.45 * size
        - final_total
        - (
            burned
            + cell_carry
            + glial_carry
            + forwarding
            + glial_loss
            + circ_loss
            + spent_rel
            + spent_upk
            + spent_vaso
            + spent_adrenal
            + spent_mito_move
            + spent_tnt
            + cell_over
        )
    )
    mito_error = abs(init_mito_total - float(cell_mito.sum() + glial_mito.sum()) - mito_damaged)
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "miro_moved": eval_miro_moved,
        "tnt_moved": eval_tnt_moved,
        "ledger_error": float(max(fuel_error, mito_error)),
        "fuel_error": float(fuel_error),
        "mito_error": float(mito_error),
    }


def run_mitochondrial_suite(seeds: int = 16, physiology: str = "bioenergetic") -> dict:
    arms = ("static_no_mito", "uniform_diff", "miro_only", "mito_yoked", "mito_full")
    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in ("clean", "noisy", "burst"):
            w = make_partitioned_large_environment(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {
                        "static_no_mito": run_mitochondrial_trial(
                            w, LOCKED_SETTING, tr, use_miro=False, use_tnt=False, seed=seed, physiology=physiology
                        ),
                        "uniform_diff": run_mitochondrial_trial(
                            w, LOCKED_SETTING, tr, use_miro=False, use_tnt=False, uniform_diff=True, seed=seed,
                            physiology=physiology,
                        ),
                        "miro_only": run_mitochondrial_trial(
                            w, LOCKED_SETTING, tr, use_miro=True, use_tnt=False, seed=seed, physiology=physiology
                        ),
                        "mito_yoked": run_mitochondrial_trial(
                            w, LOCKED_SETTING, tr, use_miro=True, use_tnt=True, yoked_routing=True, seed=seed,
                            physiology=physiology,
                        ),
                        "mito_full": run_mitochondrial_trial(
                            w, LOCKED_SETTING, tr, use_miro=True, use_tnt=True, seed=seed, physiology=physiology
                        ),
                    },
                }
            )
    return _summarize(
        rows,
        arms,
        [
            ("mito_full_vs_static", "mito_full", "static_no_mito", None),
            ("mito_full_vs_uniform_diff", "mito_full", "uniform_diff", None),
            ("mito_full_vs_miro_only", "mito_full", "miro_only", None),
            ("mito_full_vs_yoked", "mito_full", "mito_yoked", None),
            ("miro_only_vs_static", "miro_only", "static_no_mito", None),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--physiology", choices=("bioenergetic", "linear"), default="bioenergetic")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()

    res = run_mitochondrial_suite(seeds=args.seeds, physiology=args.physiology)
    if args.format == "json":
        print(json.dumps(res, indent=2, allow_nan=False))
        return

    print(f"\n=== MITOCHONDRIAL DYNAMICS (Miro Ca2+-Anchoring + Astrocytic TNT Rescue, {args.physiology}) ===")
    print(f"Max ledger error (fuel & organelle): {res['max_ledger_error']:.3e}")
    for arm, m in res["summary"].items():
        print(
            f"  {arm:16s} | score={m['score']:7.2f} | ess={m['essential']:7.2f}"
            f" | miro={m['miro_moved']:5.2f} | tnt={m['tnt_moved']:5.2f}"
        )
    print("  --- Paired 95% CIs ---")
    for k, v in res["comparisons"].items():
        s, e = v["score"], v["essential"]
        print(
            f"  {k:28s} | dScore={s['mean']:+6.2f}"
            f" [{s['interval_95'][0]:+6.2f}, {s['interval_95'][1]:+6.2f}] | dEss={e['mean']:+6.2f}"
        )


if __name__ == "__main__":
    main()

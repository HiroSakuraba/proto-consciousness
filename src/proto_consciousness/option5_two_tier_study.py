"""Option 5 (v2): Two-tier ENS + InnerScreenWorkspace + Adrenal Circulatory Mobilization.

Preserves the optimal 2-tick local hemodynamic lag and models the physiological role of
the adrenal medulla (docs/brain-cell-atlas.html):
  1. Local ENS reflexes (adaptive_1hop E/I + 2x2 astrocyte/vascular tiles) handle stationary
     boundary events autonomously without escalating.
  2. Crossing fronts trigger a paid vagal PatchProposal -> InnerScreenWorkspace ignition ->
     paid systemic adrenal catecholamine broadcast.
  3. Systemic catecholamines mobilize surplus fuel from quiet vascular tiles (>45% tile_cap)
     through the circulation (with 5% circulatory loss) to depleted/warned tiles, bridging
     both local depot depletion and full-seam partitions where local ENS wiring is severed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from statistics import mean
from typing import Callable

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
from .inner_screen import InnerScreenWorkspace, PatchProposal
from .transmitter_reserve_study import (
    CAP,
    CARRY_COST,
    EVALUATE,
    OPTIONAL,
    OPTIONAL_VALUE,
    SLOT,
    TICKS,
    Environment,
    Setting,
)
from .transmitter_study import ESSENTIAL, FLOW_LOSS, RELEASE_COST

VAGAL_ESCALATION_COST = 0.02
ADRENAL_BROADCAST_COST = 0.24
ADRENAL_WINDOW = 22
ADRENAL_REFRACTORY = 30
CIRC_LOSS = 0.05  # 5% loss during systemic circulatory redistribution between tiles.
CIRC_MAX_TRANSFER = 0.60  # Max fuel mobilized per tile per tick during adrenal priming.

ARMS = (
    "nv_passive",
    "ens_only",
    "adrenal_always",
    "two_tier_full",
    "two_tier_yoked_adrenal",
    "two_tier_no_ens",
)


def make_partitioned_large_environment(
    seed: int, profile: str, width: int = 12, height: int = 4
) -> Environment:
    """48-cell sheet where phase 1 severs all 4 links across the central seam (full partition)."""
    env = make_large_environment(seed, profile, width=width, height=height)
    contacts = env.contacts.copy()
    seam = width // 2 - 1
    for y in range(height):
        a = y * width + seam
        b = a + 1
        contacts[1, a, b] = contacts[1, b, a] = 0.0
    return Environment(
        env.inlet, env.starts, env.shortage, env.warning, contacts, env.noise, env.releases
    )


def run_two_tier_v2(
    world: Environment,
    arm: str,
    setting: Setting,
    trace: CircuitTrace,
    *,
    width: int = 12,
    height: int = 4,
    use_ens: bool = True,
    use_adrenal: bool = True,
    require_crossing: bool = True,
    shift_adrenal: bool = False,
) -> dict:
    """Conserved-fuel two-tier ENS + InnerScreenWorkspace + Adrenal Circulatory Mobilization."""
    del arm
    size = world.inlet.shape[1]
    tile_of, n_tiles = build_tile_map(width, height)
    tile_cap = 4.0 * CAP * 0.55

    # Causal Stage E InnerScreenWorkspace gating.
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
            candidates = np.where(st & nbr_recent)[0] if require_crossing else np.where(st)[0]
            if len(candidates) > 0 and (tick - last_fire) >= ADRENAL_REFRACTORY:
                origin = int(candidates[0])
                vagal_sent[tick] = True
                prop = PatchProposal(
                    patch_id=int(tile_of[origin]),
                    origin=origin,
                    kind="world_shock" if require_crossing else "shortage",
                    urgency=0.85 if require_crossing else 0.60,
                    precision=0.90,
                    wave_gate=1.0,
                    neighbor_healthy=(not require_crossing),
                )
                if ws.contest([prop], tick=tick):
                    adrenal_fire[tick] = True
                    last_fire = tick
            recent_starts = np.maximum(recent_starts - 1, 0)
            recent_starts[st] = 3

    if shift_adrenal:
        adrenal_fire[EVALUATE:] = np.roll(adrenal_fire[EVALUATE:], SLOT + 11)
        vagal_sent[EVALUATE:] = np.roll(vagal_sent[EVALUATE:], SLOT + 11)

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

    # Preserve optimal 2-tick hemodynamic lag in all arms.
    deliver_t1 = np.zeros(size)
    deliver_t2 = np.zeros(size)

    essential = optional = cell_carry = glial_carry = forwarding = glial_loss = circ_loss = 0.0
    spent_rel = spent_upk = spent_vaso = spent_adrenal = cell_over = 0.0
    eval_ess = eval_opt = eval_deliv = eval_circ = eval_adrenal_cost = 0.0
    eval_ignitions = eval_hits = eval_false = 0
    stock_at_eval = 0.0

    release_cost = world.releases * RELEASE_COST if use_ens else np.zeros_like(world.inlet)

    for tick in range(TICKS):
        if tick == EVALUATE:
            stock_at_eval = float(
                cell_stock.sum() + glial_stock.sum() + deliver_t1.sum() + deliver_t2.sum()
            )

        # 1. Deliver arriving vascular shipments (2-tick lag).
        cell_stock += deliver_t1
        if tick >= EVALUATE:
            eval_deliv += float(deliver_t1.sum())
        deliver_t1 = deliver_t2
        deliver_t2 = np.zeros(size)

        # 2. Conserved inlet split (excess above tile_cap flows straight to cells).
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

        p_upk = np.minimum(trace.upkeep[tick] if use_ens else np.zeros(size), np.maximum(cell_stock, 0.0))
        cell_stock -= p_upk

        # Pay one-shot vagal escalation & adrenal broadcast costs (no continuous tonic burn).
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
            if tick >= EVALUATE:
                eval_adrenal_cost += float(p_sys.sum())

        # 3. Local ENS vasoactive trigger (untouched threshold when primed).
        if use_ens:
            requested = (trace.drive[tick] >= setting.threshold) & ~world.shortage[tick]
        else:
            requested = np.zeros(size, dtype=bool)

        if tick >= EVALUATE:
            eval_hits += int((requested & world.warning[tick]).sum())
            eval_false += int((requested & ~world.warning[tick]).sum())

        p_vaso = np.minimum(np.where(requested, VASO_CUE_COST, 0.0), np.maximum(cell_stock, 0.0))
        cell_stock -= p_vaso

        # 4. Systemic adrenal circulatory mobilization (only while primed by workspace ignition).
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
                take_frac = gross_to_take / total_avail
                taken_vec = avail * take_frac
                glial_stock -= taken_vec
                loss_c = CIRC_LOSS * gross_to_take
                net_pool = gross_to_take - loss_c
                circ_loss += loss_c
                recv_vec = need * (net_pool / total_need)
                glial_stock += recv_vec
                if tick >= EVALUATE:
                    eval_circ += net_pool

        # 5. Dispatch 2-tick vascular surge from each tile to its stressed or warned cells.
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

        # 6. Standard cell-cell exchange, essential service, optional work, carrying cost.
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
            + cell_over
        )
    )
    return {
        "score": eval_ess + OPTIONAL_VALUE * (eval_opt + final_total - stock_at_eval),
        "essential": eval_ess,
        "glial_delivered": eval_deliv,
        "circ_mobilized": eval_circ,
        "ignitions": float(eval_ignitions),
        "adrenal_cost": eval_adrenal_cost,
        "timely_warnings": eval_hits,
        "false_alarms": eval_false,
        "ledger_error": float(error),
    }


def eval_two_tier_arm(world: Environment, arm: str, setting: Setting, trace: CircuitTrace) -> dict:
    if arm == "nv_passive":
        return run_two_tier_v2(world, arm, setting, trace, use_ens=False, use_adrenal=False)
    if arm == "ens_only":
        return run_two_tier_v2(world, arm, setting, trace, use_ens=True, use_adrenal=False)
    if arm == "adrenal_always":
        return run_two_tier_v2(
            world, arm, setting, trace, use_ens=True, use_adrenal=True, require_crossing=False
        )
    if arm == "two_tier_full":
        return run_two_tier_v2(
            world, arm, setting, trace, use_ens=True, use_adrenal=True, require_crossing=True
        )
    if arm == "two_tier_yoked_adrenal":
        return run_two_tier_v2(
            world,
            arm,
            setting,
            trace,
            use_ens=True,
            use_adrenal=True,
            require_crossing=True,
            shift_adrenal=True,
        )
    if arm == "two_tier_no_ens":
        return run_two_tier_v2(
            world, arm, setting, trace, use_ens=False, use_adrenal=True, require_crossing=True
        )
    raise ValueError(f"Unknown arm: {arm}")


def run_arena(
    env_fn: Callable[[int, str], Environment],
    seeds: int = 16,
    tuning_seeds: int = 4,
) -> dict:
    tun = [
        (w, simulate_ei_myelin(w, mode="adaptive_1hop", seed=s))
        for s in range(tuning_seeds)
        for p in PROFILES
        for w in [env_fn(s, p)]
    ]
    settings: dict[str, Setting] = {}
    for arm in ("nv_passive", "ens_only", "adrenal_always", "two_tier_full", "two_tier_no_ens"):
        cands = (1.0,) if arm in ("nv_passive", "two_tier_no_ens") else (0.05, 0.10, 0.18, 0.28, 0.40)
        grid = [Setting(r, t) for r in (0.14, 0.32, 0.55, CAP) for t in cands]
        settings[arm] = max(
            grid, key=lambda st: mean(eval_two_tier_arm(w, arm, st, tr)["score"] for w, tr in tun)
        )
    settings["two_tier_yoked_adrenal"] = settings["two_tier_full"]

    rows = []
    for seed in range(30_000, 30_000 + seeds):
        for p in PROFILES:
            w = env_fn(seed, p)
            tr = simulate_ei_myelin(w, mode="adaptive_1hop", seed=seed)
            rows.append(
                {
                    "seed": seed,
                    "profile": p,
                    "arms": {arm: eval_two_tier_arm(w, arm, settings[arm], tr) for arm in ARMS},
                }
            )

    res = _summarize(
        rows,
        ARMS,
        [
            ("two_tier_vs_nv_passive", "two_tier_full", "nv_passive", None),
            ("two_tier_vs_ens_only", "two_tier_full", "ens_only", None),
            ("two_tier_vs_adrenal_always", "two_tier_full", "adrenal_always", None),
            ("two_tier_vs_yoked_adrenal", "two_tier_full", "two_tier_yoked_adrenal", None),
            ("two_tier_vs_no_ens", "two_tier_full", "two_tier_no_ens", None),
            ("clean_two_tier_vs_ens_only", "two_tier_full", "ens_only", ("clean",)),
            ("noisy_two_tier_vs_ens_only", "two_tier_full", "ens_only", ("background", "extra", "burst")),
        ],
    )
    res["settings"] = {k: asdict(v) for k, v in settings.items()}
    return res


def run_two_tier_suite(seeds: int = 16, tuning_seeds: int = 4) -> dict:
    return {
        "study": "option5_two_tier_v2",
        "seeds": seeds,
        "tuning_seeds": tuning_seeds,
        "standard_48": run_arena(make_large_environment, seeds=seeds, tuning_seeds=tuning_seeds),
        "partitioned_48": run_arena(
            make_partitioned_large_environment, seeds=seeds, tuning_seeds=tuning_seeds
        ),
    }


def _print_arena_text(title: str, res: dict) -> None:
    print(f"\n================ {title} ================")
    print(f"Max ledger error: {res['max_ledger_error']:.3e}")
    for arm, m in res["summary"].items():
        print(
            f"  {arm:24s} | score={m['score']:7.2f} | ess={m['essential']:7.2f}"
            f" | hits={m['timely_warnings']:5.1f} | false={m['false_alarms']:5.1f}"
            f" | ign={m['ignitions']:4.2f} | circ={m['circ_mobilized']:5.1f}"
            f" | glia={m['glial_delivered']:5.1f}"
        )
    print("  --- Paired 95% CIs ---")
    for k, v in res["comparisons"].items():
        s, e = v["score"], v["essential"]
        print(
            f"  {k:34s} | dScore={s['mean']:+6.2f}"
            f" [{s['interval_95'][0]:+6.2f}, {s['interval_95'][1]:+6.2f}] | dEss={e['mean']:+6.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", choices=("all", "standard", "partitioned"), default="all")
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--tuning-seeds", type=int, default=4)
    parser.add_argument("--format", choices=("json", "text"), default="json")
    args = parser.parse_args()

    out: dict = {"study": "option5_two_tier_v2", "seeds": args.seeds, "tuning_seeds": args.tuning_seeds}
    if args.arena in ("all", "standard"):
        out["standard_48"] = run_arena(
            make_large_environment, seeds=args.seeds, tuning_seeds=args.tuning_seeds
        )
    if args.arena in ("all", "partitioned"):
        out["partitioned_48"] = run_arena(
            make_partitioned_large_environment, seeds=args.seeds, tuning_seeds=args.tuning_seeds
        )

    if args.format == "text":
        if "standard_48" in out:
            _print_arena_text("ARENA A: Standard 48-Cell Sheet (2/4 seam cuts)", out["standard_48"])
        if "partitioned_48" in out:
            _print_arena_text(
                "ARENA B: Partitioned 48-Cell Sheet (Full 4/4 seam cut)", out["partitioned_48"]
            )
    else:
        print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

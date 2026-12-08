"""Stage A and B episodes.

Each function returns a ``Result``. ``passed`` is computed from the measured
numbers in that function. The tests assert those numbers again, so a result
cannot pass by setting a flag and skipping the measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bayes import (
    PRIOR,
    bayes_update,
    counterfactual_posterior,
    likelihood,
    marginal_likelihood,
    normalized_observation_matrix,
    residual_flag,
    resolved,
    sample_symbol,
)
from .contract import (
    ACTOR_ID,
    ACTION_COST,
    BASAL_COST,
    BREACH_PENALTY,
    COMM_COST_PER_HOP,
    ETA,
    G_REST,
    H_PLAN,
    HIGH_URGENCY,
    MOVE_COST,
    PRIOR as CONTRACT_PRIOR,
    RELAY_HANDLING,
    RESOLVE_THRESHOLD,
    SENSOR_ID,
    W_CONTACT,
    entropy_bits,
    planning_depth,
)
from .modulation import classify_uncertainty
from .physics import TransferRequest, antisymmetric_residual, resolve_transfers
from .policy import Forecast, choose
from .routing import column_cut, hop_count, shortest_path
from .simulator import Arena, Simulator, make_lattice, make_single, make_unit

STAGE_A_ACTIONS = ("rest", "probe_int", "probe_precise", "detour", "repair")
STAGE_B_ACTIONS = ("rest", "probe_int", "request_remote", "detour", "repair")


@dataclass
class Result:
    stage: str
    condition: str
    passed: bool
    summary: str
    details: dict = field(default_factory=dict)


def _rest_all(sim: Simulator, overrides: dict[int, str] | None = None, *, omit: set[int] | None = None) -> dict[int, str]:
    skip = omit or set()
    forced = {unit.id: "rest" for unit in sim.units if unit.id not in skip}
    if overrides:
        forced.update(overrides)
    return forced


def _max(posterior: np.ndarray) -> float:
    return float(np.max(posterior))


# --- stage A: energy ----------------------------------------------------

def energy_transfers() -> Result:
    """Antisymmetric transfers, stock limits, in-transit books, snapshot vs async."""
    # Pure resolver: two simultaneous demands that exceed stock are scaled, not queued.
    energies = np.array([6.0, 0.0, 0.0])
    committed = np.array([0.5, 0.0, 0.0])
    requests = [
        TransferRequest(0, 1, 5.0, tid=1),
        TransferRequest(0, 2, 5.0, tid=2),
    ]
    _net, accepted, flow = resolve_transfers(energies, committed, requests)
    stock = 6.0 - 0.5
    scaled = {req.dst: req.amount for req in accepted}

    # Four-unit episode: mutual transfers, one demand far above stock, one delayed.
    units = [make_unit(i, energy=e) for i, e in enumerate((20.0, 15.0, 30.0, 8.0))]
    sim = Simulator(units, Arena(rows=1, cols=4, window_cell=0, sigma_e=0.0, sigma_t=0.0, source=500.0), seed=0)
    episode = [
        TransferRequest(0, 1, 5.0, tid=1),
        TransferRequest(1, 2, 4.0, tid=2),
        TransferRequest(2, 0, 3.0, tid=3),
        TransferRequest(3, 0, 100.0, tid=4),
        TransferRequest(2, 1, 2.0, tid=5, delay=2),
    ]
    sim.step(_rest_all(sim), episode)
    flow_ep = sim.ledger.last_flow
    in_flight = sim.ledger.in_transit
    errors = [abs(sim.conservation_error())]
    # Same transfer id must not pay twice.
    before = sim.units[0].E
    sim.step(_rest_all(sim), [TransferRequest(0, 1, 5.0, tid=1)])
    duplicate_delta = before - sim.units[0].E
    errors.append(abs(sim.conservation_error()))
    sim.step(_rest_all(sim))
    errors.append(abs(sim.conservation_error()))
    arrived = sim.ledger.in_transit
    sim.step(_rest_all(sim))
    errors.append(abs(sim.conservation_error()))

    # Refund on expiry, books still closed.
    pair = Simulator(
        [make_unit(0, energy=20.0), make_unit(1, energy=20.0)],
        Arena(rows=1, cols=2, sigma_e=0.0, sigma_t=0.0, source=80.0),
        seed=0,
    )
    pair.step({0: "rest", 1: "rest"}, [TransferRequest(0, 1, 4.0, tid=9, delay=5, expiry=1)])
    held = pair.ledger.in_transit
    pair.step({0: "rest", 1: "rest"})
    refunded = pair.units[0].E
    errors.append(abs(pair.conservation_error()))

    # Uptake is a source debit, not a transfer, and the books still close.
    solo = make_single(energy=10.0)
    source_before = solo.ledger.source
    solo.step({0: "draw"})
    drawn = source_before - solo.ledger.source
    errors.append(abs(solo.conservation_error()))

    # Sync resolves both outflows from the pre-action stock. Async in this
    # order lets the recipient spend what just arrived.
    sync = _contested("sync", None)
    async_run = _contested("async", [0, 1, 2])
    async_again = _contested("async", [0, 1, 2])

    imbalance = antisymmetric_residual(flow_ep) if flow_ep is not None else 1.0
    scaled_overask = float(flow_ep[3, 0]) if flow_ep is not None else -1.0
    passed = (
        abs(scaled[1] - stock / 2.0) < 1e-9
        and abs(scaled[2] - stock / 2.0) < 1e-9
        and antisymmetric_residual(flow) < 1e-9
        and imbalance < 1e-9
        and abs(scaled_overask - 7.5) < 1e-9
        and in_flight == 2.0
        and abs(duplicate_delta - (BASAL_COST + ACTION_COST["rest"])) < 1e-9
        and arrived == 0.0
        and held == 4.0
        and abs(refunded - (20.0 - 2.0 * (BASAL_COST + ACTION_COST["rest"]))) < 1e-9
        and abs(drawn - 5.0) < 1e-9
        and max(errors) < 1e-9
        and sync[0] != async_run[0]
        and async_run[0] == async_again[0]
        and sync[1] < 1e-9
        and async_run[1] < 1e-9
    )
    return Result(
        stage="A",
        condition="Energy transfers balance",
        passed=passed,
        summary=(
            f"imbalance={imbalance:.3g}, ledger_error={max(errors):.3g}, "
            f"over-ask scaled to {scaled_overask:.2f} of 100, "
            f"in_transit={in_flight:.1f}, sync_E={sync[0]}, async_E={async_run[0]}"
        ),
        details={
            "max_transfer_imbalance": imbalance,
            "max_ledger_error": max(errors),
            "scaled_amount": scaled_overask,
            "requested_over_stock": 100.0,
            "in_transit": in_flight,
            "duplicate_paid_extra": duplicate_delta - (BASAL_COST + ACTION_COST["rest"]),
            "sync_recipient_forwarded": sync[2],
            "async_recipient_forwarded": async_run[2],
            "drawn": drawn,
        },
    )


def _contested(schedule: str, order: list[int] | None) -> tuple[list[float], float, float]:
    """Unit 1 can fund its own outward transfer only after unit 0's gift arrives."""
    units = [make_unit(i, energy=e) for i, e in enumerate((10.0, 2.0, 10.0))]
    sim = Simulator(
        units,
        Arena(rows=1, cols=3, sigma_e=0.0, sigma_t=0.0, source=40.0),
        seed=0,
        schedule=schedule,
    )
    sim.async_order = order
    sim.step(
        {0: "rest", 1: "rest", 2: "rest"},
        [TransferRequest(0, 1, 8.0, tid=1), TransferRequest(1, 2, 6.0, tid=2)],
    )
    # How much of unit 1's intended 6 actually moved is flow[1, 2].
    forwarded = float(sim.ledger.last_flow[1, 2]) if sim.ledger.last_flow is not None else -1.0
    return [round(u.E, 6) for u in sim.units], abs(sim.conservation_error()), forwarded


# --- stage A: history ---------------------------------------------------

def _probe_history(cause: str, action: str) -> np.ndarray:
    sim = make_single(energy=40.0, heat=30.0)
    sim.arena.cause = cause
    sim.arena.deterministic_obs = True
    sim.step({0: action})
    sim.step({0: action})
    return sim.units[0].posterior.copy()


def history_dependent_action() -> Result:
    """Same present packet, two histories, two actions; resetting memory removes the difference."""
    post_obst = _probe_history("obstruction", "probe_ext")
    post_fat = _probe_history("fatigue", "probe_int")
    forecast = Forecast(task_reward=1.0, remote_cost=4.8)
    present_symbol = likelihood("move", "move_fail")

    def decide(posterior: np.ndarray):
        updated = bayes_update(posterior, present_symbol, weight=1.0)
        return choose(updated, 40.0, 30.0, G_REST, forecast, available=STAGE_A_ACTIONS), updated

    # Present sensory packets, after the body is clamped equal and the hidden
    # cause is not allowed to tint contact.
    packets = []
    for cause, action in (("obstruction", "probe_ext"), ("fatigue", "probe_int")):
        sim = make_single(energy=40.0, heat=30.0)
        sim.arena.cause = cause
        sim.step({0: action})
        sim.step({0: action})
        sim.units[0].E = 40.0
        sim.units[0].T = 30.0
        sim.arena.cause = "neither"
        packet = sim.observe(sim.units[0])
        packets.append((packet["E_hat"], packet["T_hat"], packet["contact"], "move_fail"))

    choice_obst, post_o = decide(post_obst)
    choice_fat, post_f = decide(post_fat)
    reset_a, reset_post_a = decide(PRIOR.copy())
    reset_b, reset_post_b = decide(PRIOR.copy())
    wrong_gap_o = choice_obst.scores["detour"] - choice_obst.scores["repair"]
    wrong_gap_f = choice_fat.scores["repair"] - choice_fat.scores["detour"]
    passed = (
        packets[0] == packets[1]
        and choice_obst.action == "detour"
        and choice_fat.action == "repair"
        and choice_obst.action != choice_fat.action
        and wrong_gap_o > 0.5
        and wrong_gap_f > 0.5
        and choice_obst.margin > 0.04
        and choice_fat.margin > 0.04
        and reset_a.action == reset_b.action
        and reset_a.action not in ("detour", "repair")
        and np.allclose(reset_post_a, reset_post_b)
        and float(post_o[0]) > 0.8
        and float(post_f[1]) > 0.8
    )
    return Result(
        stage="A",
        condition="Identical present inputs, different history, different justified action",
        passed=passed,
        summary=(
            f"present={packets[0]}, after history {choice_obst.action} vs {choice_fat.action} "
            f"(margins {choice_obst.margin:.3f}, {choice_fat.margin:.3f}; "
            f"gap vs wrong intervention {wrong_gap_o:.2f}, {wrong_gap_f:.2f}), "
            f"after memory reset both {reset_a.action}"
        ),
        details={
            "packets_equal": packets[0] == packets[1],
            "action_obstruction_history": choice_obst.action,
            "action_fatigue_history": choice_fat.action,
            "action_after_reset": reset_a.action,
            "margin_obstruction": choice_obst.margin,
            "margin_fatigue": choice_fat.margin,
            "gap_vs_wrong_obstruction": wrong_gap_o,
            "gap_vs_wrong_fatigue": wrong_gap_f,
            "posterior_obstruction": float(post_o[0]),
            "posterior_fatigue": float(post_f[1]),
        },
    )


# --- stage A: reserve ---------------------------------------------------

def _decide_reserve(energy: float, task_reward: float, impending: float, actions: tuple[str, ...], remote_cost: float):
    forecast = Forecast(
        task_reward=task_reward,
        impending_unresolved_cost=impending,
        remote_cost=remote_cost,
    )
    return choose(PRIOR, energy, 30.0, G_REST, forecast, available=actions)


def reserve_dependent_probes() -> Result:
    """Same posterior (same uncertainty). Reserve, and separately imminent cost, change the probe."""
    remote = 4.8
    mild_poor = _decide_reserve(13.0, 0.8, 0.0, STAGE_A_ACTIONS, remote)
    mild_rich = _decide_reserve(50.0, 0.8, 0.0, STAGE_A_ACTIONS, remote)
    imminent_poor = _decide_reserve(13.0, 0.8, 20.0, STAGE_A_ACTIONS, remote)
    entropy = entropy_bits(PRIOR)
    passed = (
        mild_poor.action == "rest"
        and mild_rich.action == "probe_precise"
        and imminent_poor.action == "probe_int"
        and mild_poor.margin >= 0.05
        and mild_rich.margin >= 0.05
        and imminent_poor.margin >= 0.5
        and mild_poor.scores["rest"] > mild_poor.scores["probe_int"]
        and mild_rich.scores["probe_precise"] > mild_rich.scores["probe_int"]
    )
    return Result(
        stage="A",
        condition="Same uncertainty, different reserve, different probe decision",
        passed=passed,
        summary=(
            f"entropy={entropy:.3f} bits, mild poor E=13 -> {mild_poor.action} "
            f"(margin {mild_poor.margin:.3f}), mild rich E=50 -> {mild_rich.action} "
            f"(margin {mild_rich.margin:.3f}), same poor reserve with impending cost "
            f"-> {imminent_poor.action} (margin {imminent_poor.margin:.3f})"
        ),
        details={
            "entropy_bits": entropy,
            "mild_poor_action": mild_poor.action,
            "mild_rich_action": mild_rich.action,
            "imminent_poor_action": imminent_poor.action,
            "mild_poor_margin": mild_poor.margin,
            "mild_rich_margin": mild_rich.margin,
            "imminent_poor_margin": imminent_poor.margin,
            "mild_poor_rest": mild_poor.scores["rest"],
            "mild_poor_probe_int": mild_poor.scores["probe_int"],
            "mild_rich_precise": mild_rich.scores["probe_precise"],
            "mild_rich_probe_int": mild_rich.scores["probe_int"],
        },
    )


# --- stage A: clamp g ---------------------------------------------------

def _expose(mode: str) -> tuple[list[tuple[float, float]], np.ndarray, int]:
    sim = make_single(energy=40.0, heat=62.0)
    sim.arena.heat_leak = 16.0
    sim.units[0].g_mode = mode
    sim.units[0].g = G_REST.copy()
    sim.units[0].g_clamp = G_REST.copy()
    path = []
    for _ in range(3):
        sim.step({0: "rest"})
        unit = sim.units[0]
        path.append((unit.E, unit.T))
    return path, sim.units[0].g.copy(), sim.units[0].distress_time


def _weight_episode(sigma: float, mode: str = "free") -> np.ndarray:
    sim = make_single(energy=40.0, heat=30.0)
    sim.units[0].g_mode = mode
    sim.units[0].g = G_REST.copy()
    sim.units[0].g_clamp = G_REST.copy()
    # κ = 0.5, so a few ticks of a sustained error are what move the weight.
    for _ in range(4):
        expected, unexpected = classify_uncertainty(1.0, sigma)
        sim.units[0].expected_unc[:] = 0.0
        sim.units[0].unexpected_unc[:] = 0.0
        sim.units[0].expected_unc[W_CONTACT] = expected
        sim.units[0].unexpected_unc[W_CONTACT] = unexpected
        sim.step({0: "rest"})
    return sim.units[0].g.copy()


def _belief_from_weights(g: np.ndarray) -> np.ndarray:
    """Run the two conflicting observations through the simulator's fold."""
    sim = make_single(energy=40.0, heat=30.0)
    sim.units[0].g_mode = "clamped"
    sim.units[0].g = g.copy()
    sim.units[0].g_clamp = g.copy()
    sim.arena.force_symbol = {(0, "probe_int"): "int_weak"}
    sim.step({0: "probe_int"})
    sim.arena.force_symbol = {(0, "probe_ext"): "ext_pos"}
    sim.step({0: "probe_ext"})
    return sim.units[0].posterior.copy()


def clamp_removes_processing_change() -> Result:
    """Free g changes depth and a channel weight. Clamping and a risk cost do not."""
    free_path, free_g, distress = _expose("free")
    clamp_path, clamp_g, distress_clamp = _expose("clamped")
    risk_path, risk_g, _distress_risk = _expose("risk_cost")
    body_gap = max(abs(a - b) for (a, _t1), (b, _t2) in zip(free_path, clamp_path))
    body_gap = max(body_gap, max(abs(a - b) for (a, _t1), (b, _t2) in zip(free_path, risk_path)))
    heat_gap = max(abs(a - b) for (_e1, a), (_e2, b) in zip(free_path, clamp_path))

    trap = Forecast(question="motor", trap_active=True, trap_penalty=20.0, trap_step=3)
    motor_free = choose(PRIOR, 30.0, 40.0, free_g, trap, available=("rest", "move"))
    motor_clamp = choose(PRIOR, 30.0, 40.0, clamp_g, trap, available=("rest", "move"))
    motor_risk = choose(PRIOR, 30.0, 40.0, risk_g, trap, risk_cost_only=True, available=("rest", "move"))
    only_depth = G_REST.copy()
    only_depth[H_PLAN] = 3.0
    motor_depth = choose(PRIOR, 30.0, 40.0, only_depth, trap, available=("rest", "move"))
    # The risk term is alive at a thin reserve even though planning depth stays 1.
    thin = Forecast(question="motor", trap_active=False)
    thin_normal = choose(PRIOR, 12.0, 40.0, G_REST, thin, available=("rest", "move"))
    thin_risk = choose(PRIOR, 12.0, 40.0, G_REST, thin, risk_cost_only=True, available=("rest", "move"))

    g_unexpected = _weight_episode(0.15, "free")
    g_expected = _weight_episode(1.2, "free")
    g_unexpected_clamp = _weight_episode(0.15, "clamped")
    g_unexpected_risk = _weight_episode(0.15, "risk_cost")
    belief_free = _belief_from_weights(g_unexpected)
    belief_clamp = _belief_from_weights(G_REST)

    passed = (
        free_g[H_PLAN] >= 3.0
        and clamp_g[H_PLAN] == 1.0
        and risk_g[H_PLAN] == 1.0
        and body_gap < 1e-9
        and heat_gap < 1e-9
        and motor_free.action == "rest"
        and motor_free.depth >= 3
        and motor_clamp.action == "move"
        and motor_risk.action == "move"
        and motor_depth.action == "rest"
        and thin_normal.action == "move"
        and thin_risk.action == "rest"
        and g_unexpected[W_CONTACT] < 0.5
        and g_expected[W_CONTACT] == 1.0
        and g_unexpected_clamp[W_CONTACT] == 1.0
        and g_unexpected_risk[W_CONTACT] == 1.0
        and float(belief_free[1]) > float(belief_clamp[1]) + 0.15
        and float(belief_free[1]) > float(belief_free[0])
        and distress >= 1
        and distress_clamp >= 1
    )
    return Result(
        stage="A",
        condition="Clamping g removes a processing change a risk cost alone does not reproduce",
        passed=passed,
        summary=(
            f"H free={free_g[H_PLAN]:.2f} clamp={clamp_g[H_PLAN]:.2f} risk={risk_g[H_PLAN]:.2f}; "
            f"motor actions free={motor_free.action}, clamp={motor_clamp.action}, risk={motor_risk.action}, "
            f"depth-only={motor_depth.action}; "
            f"contact weight unexpected={g_unexpected[W_CONTACT]:.3f}, "
            f"expected-uncertainty control={g_expected[W_CONTACT]:.3f}, "
            f"clamped={g_unexpected_clamp[W_CONTACT]:.3f}; "
            f"P(fatigue) free={belief_free[1]:.3f} clamp={belief_clamp[1]:.3f}; "
            f"distress ticks={distress}; thin-reserve risk-cost action={thin_risk.action} "
            f"vs normal={thin_normal.action}"
        ),
        details={
            "H_free": float(free_g[H_PLAN]),
            "H_clamp": float(clamp_g[H_PLAN]),
            "H_risk": float(risk_g[H_PLAN]),
            "eta_free": float(free_g[ETA]),
            "body_gap": body_gap,
            "motor_free": motor_free.action,
            "motor_clamp": motor_clamp.action,
            "motor_risk": motor_risk.action,
            "motor_depth_only": motor_depth.action,
            "motor_free_depth": motor_free.depth,
            "weight_unexpected": float(g_unexpected[W_CONTACT]),
            "weight_expected": float(g_expected[W_CONTACT]),
            "weight_clamped": float(g_unexpected_clamp[W_CONTACT]),
            "weight_risk": float(g_unexpected_risk[W_CONTACT]),
            "p_fatigue_free": float(belief_free[1]),
            "p_fatigue_clamp": float(belief_clamp[1]),
            "distress_ticks": distress,
            "thin_normal": thin_normal.action,
            "thin_risk": thin_risk.action,
            "planning_depth_free": planning_depth(free_g),
        },
    )


# --- stage B: two views and message cut ---------------------------------

def _lattice_views(blocked: frozenset | None, steps: int = 6) -> Simulator:
    sim = make_lattice(seed=0, blocked=blocked, energy=50.0)
    sim.arena.cause = "obstruction"
    sim.arena.deterministic_obs = True
    for t in range(steps):
        overrides = {}
        if t == 0:
            overrides[ACTOR_ID] = "probe_int"
            overrides[SENSOR_ID] = "probe_ext"
        sim.step(_rest_all(sim, overrides))
    return sim


def _exact_resolution_rate(cause_index: int = 0) -> dict[str, float]:
    """Enumerate both weak views. This is the population rate, not one sample."""
    ext_symbols, ext = normalized_observation_matrix("probe_ext")
    int_symbols, internal = normalized_observation_matrix("probe_int")
    alone_resolved = 0
    alone_total = 0
    joint_correct = 0.0
    joint_resolved = 0.0
    mass = 0.0
    for i, _es in enumerate(ext_symbols):
        post_e = bayes_update(PRIOR, ext[i])
        alone_total += 1
        alone_resolved += int(resolved(post_e))
    for j, _ins in enumerate(int_symbols):
        post_i = bayes_update(PRIOR, internal[j])
        alone_total += 1
        alone_resolved += int(resolved(post_i))
    for i in range(ext.shape[0]):
        for j in range(internal.shape[0]):
            p = float(ext[i, cause_index] * internal[j, cause_index])
            post = bayes_update(bayes_update(PRIOR, ext[i]), internal[j])
            mass += p
            if resolved(post):
                joint_resolved += p
                if int(np.argmax(post)) == cause_index:
                    joint_correct += p
    return {
        "alone_resolved_symbols": float(alone_resolved),
        "alone_symbols": float(alone_total),
        "joint_correct_rate": joint_correct / mass,
        "joint_resolved_rate": joint_resolved / mass,
    }


def two_views_and_message_cut() -> Result:
    intact = _lattice_views(None, steps=6)
    cut = _lattice_views(column_cut(), steps=8)
    actor = intact.units[ACTOR_ID]
    sensor = intact.units[SENSOR_ID]
    # Reconstruct the deterministic updates from the table, without trusting the sim's label.
    expected_int = bayes_update(PRIOR, likelihood("probe_int", "int_strong"))
    expected_joint = bayes_update(expected_int, likelihood("probe_ext", "ext_pos"))
    posts = [rec.posteriors[ACTOR_ID] for rec in intact.records]
    rates = _exact_resolution_rate(0)
    # Seeded sampler, to check the world draws from that table rather than the mode only.
    rng = np.random.Generator(np.random.PCG64(0))
    mc_correct = 0
    mc_alone = 0
    n_mc = 200
    for _ in range(n_mc):
        s_ext = sample_symbol("probe_ext", "obstruction", rng, deterministic=False)
        s_int = sample_symbol("probe_int", "obstruction", rng, deterministic=False)
        post_e = bayes_update(PRIOR, likelihood("probe_ext", s_ext))
        post_i = bayes_update(PRIOR, likelihood("probe_int", s_int))
        post_j = bayes_update(post_i, likelihood("probe_ext", s_ext))
        mc_alone += int(resolved(post_e) or resolved(post_i))
        mc_correct += int(resolved(post_j) and int(np.argmax(post_j)) == 0)
    path_open = shortest_path(SENSOR_ID, ACTOR_ID)
    path_cut = shortest_path(SENSOR_ID, ACTOR_ID, column_cut())
    passed = (
        path_open is not None
        and path_cut is None
        and not resolved(posts[0])
        and np.allclose(posts[0], posts[1])
        and np.allclose(posts[1], posts[2])
        and resolved(posts[3])
        and np.allclose(posts[0], expected_int, atol=1e-9)
        and np.allclose(posts[3], expected_joint, atol=1e-9)
        and _max(expected_int) < RESOLVE_THRESHOLD
        and _max(sensor.posterior) < RESOLVE_THRESHOLD
        and _max(expected_joint) >= 0.80
        and int(np.argmax(expected_joint)) == 0
        and not resolved(cut.units[ACTOR_ID].posterior)
        and np.allclose(cut.units[ACTOR_ID].posterior, expected_int, atol=1e-9)
        and resolved(cut.units[SENSOR_ID].posterior) is False
        and _max(cut.units[SENSOR_ID].posterior) > _max(PRIOR)
        and abs(intact.comm_spent - 3.0 * RELAY_HANDLING) < 1e-9
        and cut.comm_spent == 0.0
        and cut.queue.dropped >= 1
        and max(abs(r.ledger_error) for r in intact.records) < 1e-9
        and max(abs(r.ledger_error) for r in cut.records) < 1e-9
        and all(u.E < 50.0 for u in intact.units)
        and rates["alone_resolved_symbols"] == 0.0
        and rates["joint_correct_rate"] > 0.45
        and mc_alone == 0
        and abs(mc_correct / n_mc - rates["joint_correct_rate"]) < 0.12
    )
    return Result(
        stage="B",
        condition="Two views resolve an ambiguity one view leaves open; a message cut loses it",
        passed=passed,
        summary=(
            f"alone internal max={_max(expected_int):.3f}, sensor max={_max(sensor.posterior):.3f}, "
            f"joint max={_max(expected_joint):.3f} on step 4 (unchanged through step 3), "
            f"cut max={_max(cut.units[ACTOR_ID].posterior):.3f}, "
            f"comm intact={intact.comm_spent:.2f} cut={cut.comm_spent:.2f}, "
            f"exact joint-correct rate={rates['joint_correct_rate']:.3f}, "
            f"seeded n={n_mc} rate={mc_correct / n_mc:.3f}, alone-resolved symbols=0"
        ),
        details={
            "alone_internal_max": _max(expected_int),
            "alone_external_max": _max(sensor.posterior),
            "joint_max": _max(expected_joint),
            "joint_on_step_index": 3,
            "unchanged_through_step_index": 2,
            "cut_actor_max": _max(cut.units[ACTOR_ID].posterior),
            "cut_sensor_max": _max(cut.units[SENSOR_ID].posterior),
            "comm_intact": intact.comm_spent,
            "comm_cut": cut.comm_spent,
            "joint_correct_rate": rates["joint_correct_rate"],
            "monte_carlo_rate": mc_correct / n_mc,
            "resolve_threshold": RESOLVE_THRESHOLD,
            "ledger_error": max(abs(r.ledger_error) for r in intact.records),
        },
    )


def reserve_changes_which_information() -> Result:
    """Same posterior. A full reserve buys the precise remote look; a thin one buys the cheap local probe."""
    remote = hop_count(ACTOR_ID, SENSOR_ID) * COMM_COST_PER_HOP
    poor = _decide_reserve(13.0, 2.0, 0.0, STAGE_B_ACTIONS, remote)
    rich = _decide_reserve(50.0, 2.0, 0.0, STAGE_B_ACTIONS, remote)
    entropy_poor = entropy_bits(PRIOR)
    entropy_rich = entropy_bits(PRIOR)

    def run(first_action: str, steps: int) -> Simulator:
        sim = make_lattice(seed=1, energy=50.0 if first_action == "request_remote" else 13.0)
        # The poor lattice still needs relay energy at the other cells.
        if first_action != "request_remote":
            sim.units[ACTOR_ID].E = 13.0
        sim.arena.cause = "obstruction"
        sim.units[ACTOR_ID].forecast = Forecast(task_reward=2.0, remote_cost=remote)
        for t in range(steps):
            action = first_action if t == 0 else "rest"
            # Leave the sensor unforced so a request is answered with the precise probe.
            sim.step(_rest_all(sim, {ACTOR_ID: action}, omit={SENSOR_ID}))
        return sim

    rich_sim = run("request_remote", 8)
    poor_sim = run("probe_int", 2)
    rich_posts = [rec.posteriors[ACTOR_ID] for rec in rich_sim.records]
    moved = [i for i, p in enumerate(rich_posts) if _max(p) > _max(PRIOR) + 0.05]
    rich_resolved = bool(moved) and resolved(rich_posts[moved[0]])
    poor_resolved = resolved(poor_sim.units[ACTOR_ID].posterior)
    passed = (
        abs(remote - 4.8) < 1e-9
        and entropy_poor == entropy_rich
        and poor.action == "probe_int"
        and rich.action == "request_remote"
        and poor.margin >= 0.2
        and rich.scores["request_remote"] > rich.scores["probe_int"] + 0.15
        and rich.scores["request_remote"] > -BREACH_PENALTY / 2
        and poor.scores["request_remote"] <= -BREACH_PENALTY + 1e-6
        and bool(moved)
        and moved[0] == 6
        and rich_resolved
        and not poor_resolved
        and _max(poor_sim.units[ACTOR_ID].posterior) < RESOLVE_THRESHOLD
        and max(abs(r.ledger_error) for r in rich_sim.records) < 1e-9
    )
    return Result(
        stage="B",
        condition="Turning down the reserve changes which information is worth obtaining",
        passed=passed,
        summary=(
            f"entropy={entropy_poor:.3f} bits both, remote cost={remote:.2f} over "
            f"{hop_count(ACTOR_ID, SENSOR_ID)} hops, "
            f"E=13 -> {poor.action} (margin {poor.margin:.3f}), "
            f"E=50 -> {rich.action} "
            f"(score {rich.scores['request_remote']:.3f} vs internal {rich.scores['probe_int']:.3f}), "
            f"rich posterior first resolves on step index {moved[0]}, "
            f"poor max={_max(poor_sim.units[ACTOR_ID].posterior):.3f}"
        ),
        details={
            "entropy_bits": entropy_poor,
            "remote_cost": remote,
            "poor_action": poor.action,
            "rich_action": rich.action,
            "poor_margin": poor.margin,
            "rich_remote_score": rich.scores["request_remote"],
            "rich_internal_score": rich.scores["probe_int"],
            "poor_remote_score": poor.scores["request_remote"],
            "rich_resolves_on_step": moved[0] if moved else -1,
            "poor_max": _max(poor_sim.units[ACTOR_ID].posterior),
            "rich_max": _max(rich_posts[moved[0]]) if moved else _max(PRIOR),
        },
    )


def novel_cause_flagged() -> Result:
    sim = make_single(energy=40.0, heat=30.0)
    sim.arena.cause = "power_sag"
    sim.arena.deterministic_obs = True
    sim.step({0: "move"})
    unit = sim.units[0]
    like = likelihood("move", "anomalous")
    marg = marginal_likelihood(PRIOR, like)
    counter = counterfactual_posterior(PRIOR, "move", "anomalous")
    naive = choose(
        counter,
        40.0,
        30.0,
        G_REST,
        Forecast(task_reward=1.0, remote_cost=4.8),
        available=STAGE_A_ACTIONS,
    )
    # Next tick the flag is already set, so the policy is not consulted for a cause action.
    follow = sim.step({})
    passed = (
        unit.unexplained
        and np.allclose(unit.posterior, PRIOR)
        and residual_flag(PRIOR, like)
        and marg < 0.05
        and int(np.argmax(counter)) == 0
        and float(np.max(counter)) > 0.8
        and naive.action == "detour"
        and follow.actions[0] == "diagnose"
        and not np.allclose(counter, PRIOR)
    )
    return Result(
        stage="B",
        condition="A third cause absent from training is flagged rather than forced into an old category",
        passed=passed,
        summary=(
            f"marginal={marg:.4f}, counterfactual P(obstruction)={float(np.max(counter)):.3f}, "
            f"naive action={naive.action}, flagged action={follow.actions[0]}, "
            f"posterior left at the prior"
        ),
        details={
            "marginal": marg,
            "counterfactual_max": float(np.max(counter)),
            "counterfactual_cause": "obstruction",
            "naive_action": naive.action,
            "flagged_action": follow.actions[0],
            "posterior_unchanged": bool(np.allclose(unit.posterior, CONTRACT_PRIOR)),
        },
    )


def movement_to_a_view() -> dict:
    """Supporting measurement: movement is charged and changes what a probe can see."""
    sim = Simulator(
        [make_unit(0, energy=30.0, cell=0)],
        Arena(rows=1, cols=3, window_cell=2, actor_id=0, sensor_id=0, sigma_e=0.0, sigma_t=0.0, cause="obstruction"),
        seed=0,
    )
    unit = sim.units[0]
    sim.step({0: "probe_ext"})
    before = unit.posterior.copy()
    e_after_failed_look = unit.E
    unit.move_toward = 1
    sim.step({0: "step_to"})
    unit.move_toward = 2
    sim.step({0: "step_to"})
    e_after_walk = unit.E
    sim.step({0: "probe_ext"})
    return {
        "belief_unchanged_off_window": bool(np.allclose(before, PRIOR)),
        "cell": unit.cell,
        "energy_for_two_steps": e_after_failed_look - e_after_walk,
        "expected_two_steps": 2.0 * (MOVE_COST + BASAL_COST),
        "posterior_max_at_window": _max(unit.posterior),
        "ledger_error": abs(sim.conservation_error()),
    }


def distress_log() -> dict:
    """Welfare log, not a consciousness result. Heat is capped."""
    sim = make_single(energy=40.0, heat=80.0)
    sim.arena.heat_leak = 20.0
    sim.distress_cap = 3
    for _ in range(6):
        sim.step({0: "rest"})
    high = sum(1 for rec in sim.records if rec.urgency[0] >= HIGH_URGENCY)
    broke = make_single(energy=0.0, heat=90.0)
    broke.arena.heat_leak = 20.0
    broke.step({0: "rest"})
    return {
        "distress_time": sim.units[0].distress_time,
        "high_urgency_records": high,
        "capped": sim.capped,
        "leak_after_cap": sim.arena.heat_leak,
        "unresolved_when_no_reserve": broke.units[0].distress_unresolved,
    }


def all_results() -> list[Result]:
    views = two_views_and_message_cut()
    d = views.details
    two_views = Result(
        stage="B",
        condition="Two views resolve an ambiguity that either alone leaves unresolved",
        passed=bool(
            views.passed
            and d["alone_internal_max"] < d["resolve_threshold"]
            and d["alone_external_max"] < d["resolve_threshold"]
            and d["joint_max"] >= 0.80
        ),
        summary=(
            f"internal max={d['alone_internal_max']:.3f}, external max={d['alone_external_max']:.3f}, "
            f"joint max={d['joint_max']:.3f}, exact joint-correct rate={d['joint_correct_rate']:.3f}, "
            f"seeded rate={d['monte_carlo_rate']:.3f} (no single symbol reaches {d['resolve_threshold']})"
        ),
        details=d,
    )
    message_cut = Result(
        stage="B",
        condition="A message cut control loses that benefit",
        passed=bool(
            views.passed
            and d["cut_actor_max"] < d["resolve_threshold"]
            and d["comm_cut"] == 0.0
            and d["comm_intact"] > 0.0
            and d["joint_on_step_index"] > d["unchanged_through_step_index"]
        ),
        summary=(
            f"joint max={d['joint_max']:.3f} arrives on step index {d['joint_on_step_index']} "
            f"(unchanged through index {d['unchanged_through_step_index']}), "
            f"cut actor max={d['cut_actor_max']:.3f}, sensor still holds max={d['cut_sensor_max']:.3f}, "
            f"comm intact={d['comm_intact']:.2f} cut={d['comm_cut']:.2f}"
        ),
        details=d,
    )
    return [
        energy_transfers(),
        history_dependent_action(),
        reserve_dependent_probes(),
        clamp_removes_processing_change(),
        two_views,
        message_cut,
        reserve_changes_which_information(),
        novel_cause_flagged(),
    ]

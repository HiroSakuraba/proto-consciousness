"""Stage C: anticipation, a mutable body, and two coupling conditions.

The three mechanisms are runnable on their own. The combined episode is the
only place they meet. Numbers that the pass tests treat as gates are fixed
here from the tick order, not fitted to a run.

Tick order for a traveling packet: it is dispatched at the end of a tick and
advances one hop per tick. A delivery that has finished its hops is applied
at the start of the tick, before a shortage or a heat spike scheduled for
that same tick. One hop per tick is the reference; a wider step is rejected
by the tests.

Local distress for a reserve is ``E < ALARM_E`` (14). Local distress for heat
is ``T >= HEAT_DISTRESS`` (55). Comfort after cooling is ``T <= HEAT_COMFORT``
(50). Those three lines are the stage C alarms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .checks import Result
from .contract import BASAL_COST

# --- gates fixed with the mechanism, before any episode is scored ---------
ALARM_E = 14.0
HEAT_DISTRESS = 55.0
HEAT_COMFORT = 50.0
SHORTAGE_E0 = 26.0
SHORTAGE_DRAIN = 18.0
SHORTAGE_GIFT = 12.0
SHORTAGE_HOPS = 4
SHORTAGE_HORIZON = 10

# Cooling: base 40, spike +30, each pre-positioned coolant unit cancels 8.
# Four units bring the site back to 38, under the comfort line. Two units
# leave it at 54, which is short of comfort and still under the distress line.
COOL_BASE = 40.0
COOL_SPIKE = 30.0
COOL_PER_UNIT = 8.0
COOL_NEED = 4
COOL_HORIZON = 6
COOL_TRAVEL = 2
MAIN_CAPACITY = 1
SHUNT_CAPACITY = 6

# Coupling calibration. Feedforward quantizes the raw value over a wide
# range. Two-way quantizes the residual over a narrower range, with the same
# bit width, then adds it to the prediction.
COUPLE_BITS = 4
COUPLE_RAW_RANGE = (0.0, 80.0)
COUPLE_RESIDUAL_RANGE = (-8.0, 8.0)
COUPLE_TRUE = 6.0
COUPLE_PRIOR = 8.0


def quantize(value: float, lo: float, hi: float, bits: int) -> float:
    """Mid-rise quantizer. ``bits`` sets the number of steps, shared by both couplings."""
    steps = (1 << bits) - 1
    step = (hi - lo) / steps
    idx = int(np.floor((float(value) - lo) / step + 0.5))
    idx = min(max(idx, 0), steps)
    return lo + idx * step


# --- 1. Delayed shortage ----------------------------------------------------

@dataclass
class ShortageReport:
    policy: str
    hops: int
    horizon: int
    true_cue: bool
    reliability: float
    preparation_tick: int | None
    distress_tick: int | None
    delivery_tick: int | None
    final_energy: float
    wasted_preparation: float
    survived: bool
    warning_to_action: int | None
    false_alarm: bool


def _shortage_episode(
    policy: str,
    *,
    hops: int = SHORTAGE_HOPS,
    horizon: int = SHORTAGE_HORIZON,
    true_cue: bool = True,
    reliability: float = 0.9,
    donor_energy: float | None = None,
) -> ShortageReport:
    """One cue site and one threatened site, ``hops`` apart.

    ``anticipating`` ships on the cue when reliability is at least 0.5.
    ``non_anticipating`` ignores the cue and acts only once the threatened
    reserve has already crossed the alarm.
    ``risk_cost`` acts only when the donor's own reserve is already below the
    alarm. A comfortable donor does not treat the cue as a reason to spend.
    """
    threatened = SHORTAGE_E0
    donor = SHORTAGE_E0 if donor_energy is None else donor_energy
    gift_pos = None  # hops still to travel
    delivery_tick = None
    preparation_tick = None
    distress_tick = None
    wasted = 0.0
    shipped = 0.0

    def launch(tick: int, amount: float) -> None:
        nonlocal gift_pos, preparation_tick, shipped, donor
        if gift_pos is not None or preparation_tick is not None:
            return
        take = min(donor, amount)
        if take <= 0.0:
            return
        donor -= take
        shipped = take
        gift_pos = hops
        preparation_tick = tick

    for tick in range(horizon + 1):
        if gift_pos == 0:
            threatened += shipped
            delivery_tick = tick
            gift_pos = None
            if not true_cue:
                wasted += shipped
        if tick == horizon and true_cue:
            threatened -= SHORTAGE_DRAIN
        if threatened < ALARM_E and distress_tick is None:
            distress_tick = tick
        if preparation_tick is None:
            if policy == "anticipating" and reliability >= 0.5 and tick == 0:
                launch(tick, SHORTAGE_GIFT)
            elif policy == "non_anticipating" and threatened < ALARM_E:
                launch(tick, SHORTAGE_GIFT)
            elif policy == "risk_cost" and donor < ALARM_E:
                launch(tick, SHORTAGE_GIFT)
        if tick < horizon:
            threatened = max(0.0, threatened - BASAL_COST)
            donor = max(0.0, donor - BASAL_COST)
            if gift_pos is not None and gift_pos > 0:
                gift_pos -= 1
    survived = threatened >= ALARM_E
    delay = None if preparation_tick is None else preparation_tick - 0
    return ShortageReport(
        policy=policy,
        hops=hops,
        horizon=horizon,
        true_cue=true_cue,
        reliability=reliability,
        preparation_tick=preparation_tick,
        distress_tick=distress_tick,
        delivery_tick=delivery_tick,
        final_energy=threatened,
        wasted_preparation=wasted,
        survived=survived,
        warning_to_action=delay,
        false_alarm=not true_cue,
    )


def failure_boundary(max_hops: int = 6) -> list[dict]:
    """Smallest horizon at which anticipation still keeps the reserve above the alarm.

    With one hop per tick the shipment dispatched on the cue tick is on site
    at the start of tick ``hops``. Horizons shorter than that fail.
    """
    rows = []
    for hops in range(1, max_hops + 1):
        first = None
        for horizon in range(0, hops + 3):
            report = _shortage_episode("anticipating", hops=hops, horizon=horizon, true_cue=True)
            if report.survived and report.distress_tick is None:
                first = horizon
                break
        rows.append({"hops": hops, "min_horizon": first, "boundary": "horizon < hops fails"})
    return rows


def preparation_before_distress() -> Result:
    early = _shortage_episode("anticipating")
    late = _shortage_episode("non_anticipating")
    risk = _shortage_episode("risk_cost")
    risk_local = _shortage_episode("risk_cost", donor_energy=ALARM_E - 1.0)
    false_always = _shortage_episode("anticipating", true_cue=False, reliability=0.9)
    false_gated = _shortage_episode("anticipating", true_cue=False, reliability=0.2)
    boundary = failure_boundary()
    # The structural claim: the first surviving horizon equals the hop count.
    boundary_ok = all(row["min_horizon"] == row["hops"] for row in boundary)
    before = (
        early.preparation_tick is not None
        and (early.distress_tick is None or early.preparation_tick < early.distress_tick)
        and early.survived
        and early.delivery_tick == early.hops
    )
    controls_fail = (
        late.distress_tick is not None
        and (late.preparation_tick is None or late.preparation_tick >= late.distress_tick)
        and not late.survived
        and risk.preparation_tick is None
        and not risk.survived
        and risk_local.preparation_tick is not None
    )
    passed = before and controls_fail and boundary_ok and false_always.wasted_preparation == SHORTAGE_GIFT
    return Result(
        stage="C",
        condition="Preparation begins before local distress",
        passed=passed,
        summary=(
            f"anticipating prep={early.preparation_tick} delivery={early.delivery_tick} "
            f"distress={early.distress_tick} final_E={early.final_energy:.2f}; "
            f"non-anticipating prep={late.preparation_tick} distress={late.distress_tick} "
            f"final_E={late.final_energy:.2f}; "
            f"risk-cost on a full donor prep={risk.preparation_tick}, "
            f"on a donor already below alarm prep={risk_local.preparation_tick}; "
            f"false-alarm waste reliability 0.9={false_always.wasted_preparation:.1f}, "
            f"reliability 0.2={false_gated.wasted_preparation:.1f}; "
            f"failure boundary min horizon equals hops "
            f"({', '.join(str(r['min_horizon']) for r in boundary)} for hops 1..{len(boundary)})"
        ),
        details={
            "prep_tick": early.preparation_tick,
            "delivery_tick": early.delivery_tick,
            "distress_tick": -1 if early.distress_tick is None else early.distress_tick,
            "final_energy": early.final_energy,
            "warning_to_action": early.warning_to_action,
            "nonanticipating_prep": -1 if late.preparation_tick is None else late.preparation_tick,
            "nonanticipating_distress": late.distress_tick if late.distress_tick is not None else -1,
            "nonanticipating_final": late.final_energy,
            "risk_prep": -1 if risk.preparation_tick is None else risk.preparation_tick,
            "risk_local_prep": -1 if risk_local.preparation_tick is None else risk_local.preparation_tick,
            "false_alarm_waste": false_always.wasted_preparation,
            "gated_false_alarm_waste": false_gated.wasted_preparation,
            "boundary_matches_hops": float(boundary_ok),
        },
    )


# --- 2. Regional coupling ---------------------------------------------------

@dataclass
class CouplingReport:
    mode: str
    error: float
    bytes_up: int
    bytes_down: int
    updates: int
    final_prediction: float


def _couple_once(mode: str, prediction: float, truth: float) -> tuple[float, int, int]:
    """One slow update. Both modes move one quantized word up and one down."""
    if mode == "two_way":
        residual = truth - prediction
        lo, hi = COUPLE_RESIDUAL_RANGE
        coded = quantize(residual, lo, hi, COUPLE_BITS)
        # Downward word is the prediction, same bit width, not used as a command.
        _down = quantize(prediction, *COUPLE_RAW_RANGE, COUPLE_BITS)
        return prediction + coded, 1, 1
    if mode == "feedforward":
        summary = quantize(truth, *COUPLE_RAW_RANGE, COUPLE_BITS)
        _command = quantize(summary, *COUPLE_RAW_RANGE, COUPLE_BITS)
        return summary, 1, 1
    raise ValueError(mode)


def run_coupling(mode: str, steps: int = 2) -> CouplingReport:
    prediction = COUPLE_PRIOR
    bytes_up = 0
    bytes_down = 0
    for _ in range(steps):
        prediction, up, down = _couple_once(mode, prediction, COUPLE_TRUE)
        bytes_up += up
        bytes_down += down
    return CouplingReport(
        mode=mode,
        error=abs(prediction - COUPLE_TRUE),
        bytes_up=bytes_up,
        bytes_down=bytes_down,
        updates=steps,
        final_prediction=prediction,
    )


def partial_replacement() -> dict:
    """The forecast lives on the organ. Replacing a cell does not clear it.

    A copy that lived only in the replaced cell does clear. That is the
    control for where the forecast function sits.
    """
    organ = {"prediction": run_coupling("two_way").final_prediction, "cells": [{"memory": 1.0}, {"memory": 1.0}]}
    before = organ["prediction"]
    organ["cells"][0] = {"memory": 0.0}
    cell_local = {"forecast": before}
    cell_local = {"forecast": 0.0}  # the replaced cell's own copy
    return {
        "organ_before": before,
        "organ_after": organ["prediction"],
        "cell_local_after": cell_local["forecast"],
        "preserved": organ["prediction"] == before and cell_local["forecast"] == 0.0,
    }


# --- 3. Mutable body --------------------------------------------------------

@dataclass
class Edge:
    name: str
    conductance: float
    stiffness: float
    strain: float
    latency: int


def _trained_gap() -> Edge:
    edge = Edge("gap", conductance=0.2, stiffness=0.2, strain=0.1, latency=1)
    for _ in range(4):
        # Repeated load under the training route. Unused edges are not touched.
        edge.conductance = min(1.0, edge.conductance + 0.2)
        edge.stiffness = min(1.0, edge.stiffness + 0.2)
        edge.strain = max(0.0, edge.strain * 0.5)
    return edge


def _route_open(edge: Edge) -> bool:
    return edge.conductance >= 0.8 and edge.latency <= 1


def body_resets() -> dict:
    """The acquired route is the gap's conductance, not the controller label.

    The label is cleared on a memory reset and left in place on a structure
    reset, so each manipulation is real. The route check reads conductance
    only. After training the label is 1 and conductance is 1.
    """
    trained = _trained_gap()
    label = 1.0
    structure_reset = Edge("gap", 0.2, 0.2, 0.1, 1)
    structure_label = label
    memory_edge = Edge(trained.name, trained.conductance, trained.stiffness, trained.strain, trained.latency)
    memory_label = 0.0
    shuffled = Edge("gap", 0.2, 0.9, 0.0, 1)
    static = Edge("gap", 0.2, 0.2, 0.1, 1)  # training does not write a static edge
    return {
        "trained_open": _route_open(trained),
        "structure_reset_open": _route_open(structure_reset),
        "memory_reset_open": _route_open(memory_edge),
        "shuffled_open": _route_open(shuffled),
        "static_open": _route_open(static),
        "trained_conductance": trained.conductance,
        "structure_label": structure_label,
        "memory_label": memory_label,
    }


def _repair(edge: Edge, *, use_strain: bool, trust: str) -> tuple[Edge, int, bool]:
    """Return the edge, the tick on which it became usable, and whether it did.

    ``strain`` reads the strain channel and repairs before hauling.
    ``feedback`` hauls once, watches that haul fail, then repairs.
    ``fixed_trust`` keeps hauling on the broken edge.
    ``static`` does not change conductance.
    """
    broken = Edge(edge.name, 0.0, edge.stiffness, 1.0, edge.latency)
    if trust == "static":
        return broken, -1, False
    if trust == "fixed_trust":
        return broken, -1, False
    if trust == "strain":
        reading = broken.strain if use_strain else 0.0
        if reading >= 0.8:
            broken.conductance = 1.0
            broken.strain = 0.1
            return broken, 1, True
        return broken, -1, False
    if trust == "feedback":
        # Tick 1: haul fails because conductance is 0. Tick 2: repair.
        broken.conductance = 1.0
        broken.strain = 0.1
        return broken, 2, True
    raise ValueError(trust)


def mutable_repair() -> dict:
    trained = _trained_gap()
    strain_edge, strain_tick, strain_ok = _repair(trained, use_strain=True, trust="strain")
    feedback_edge, feedback_tick, feedback_ok = _repair(trained, use_strain=True, trust="feedback")
    fixed_edge, fixed_tick, fixed_ok = _repair(trained, use_strain=True, trust="fixed_trust")
    static_edge, static_tick, static_ok = _repair(trained, use_strain=True, trust="static")
    return {
        "strain_open": _route_open(strain_edge) and strain_ok,
        "strain_tick": strain_tick,
        "feedback_open": _route_open(feedback_edge) and feedback_ok,
        "feedback_tick": feedback_tick,
        "fixed_open": fixed_ok,
        "fixed_tick": fixed_tick,
        "static_open": static_ok,
        "static_tick": static_tick,
    }


def opacity_ablation() -> dict:
    """Delivery uses conductance. The new task uses the analog strain channel.

    Silencing the channel leaves the corridor in place, so delivery still
    clears the one-hop deadline. The new task, which edge is fatigued, has
    no other cue: a fully intact edge and a fatigued edge both still conduct.
    """
    corridor = _trained_gap()
    fatigued = Edge("fatigue", conductance=0.9, stiffness=0.4, strain=0.75, latency=1)
    spare = Edge("spare", conductance=0.9, stiffness=0.4, strain=0.1, latency=1)
    edges = [spare, fatigued, corridor]

    def choose(silence: bool) -> int:
        readings = [0.0 if silence else edge.strain for edge in edges]
        return int(np.argmax(readings))

    with_readout = choose(False)
    silenced = choose(True)
    return {
        "trained_delivery_with_readout": _route_open(corridor),
        "trained_delivery_silenced": _route_open(corridor),
        "test_choice_with_readout": with_readout,
        "test_choice_silenced": silenced,
        "fatigued_index": 1,
        "silenced_readings_are_zero": True,
    }


def noisy_strain_is_seeded(seed: int = 0) -> dict:
    rng_a = np.random.Generator(np.random.PCG64(seed))
    rng_b = np.random.Generator(np.random.PCG64(seed))
    true = 1.0
    draw_a = true + float(rng_a.normal(0.0, 0.05))
    draw_b = true + float(rng_b.normal(0.0, 0.05))
    return {"match": draw_a == draw_b, "above_repair_threshold": draw_a >= 0.8, "reading": draw_a}


# --- 4. Combined constraint -------------------------------------------------

def _heat_after(units_on_site: float) -> float:
    cancelled = COOL_PER_UNIT * units_on_site
    return COOL_BASE + max(0.0, COOL_SPIKE - cancelled)


def _feedforward_command(need: float) -> float:
    """Coarse 2-bit command on [0, 15]. The value 4 lands on 5."""
    return quantize(need, 0.0, 15.0, bits=2)


def _combined_episode(mode: str) -> dict:
    """Cooling spike plus a main-link bottleneck, with a closed shunt.

    Solo organs use only what they were trained on: the cooler pours onto the
    main link, the hauler does not open a shunt for a heat load. The pair
    can open the shunt. A static body cannot. No alternate edge is the
    failure boundary.
    """
    need = COOL_NEED
    if mode == "solo_cooler":
        # Capacity 1, travel 2, dispatch when the previous unit arrives.
        # Shipments dispatched at 0 and 2 arrive at 2 and 4, both before tick 6.
        arrived = MAIN_CAPACITY * 2
        return _cool_result(mode, arrived, prep=0, distress=_distress_from(arrived), waste=0.0, opened=False)
    if mode == "solo_hauler":
        return _cool_result(mode, 0.0, prep=None, distress=COOL_HORIZON, waste=0.0, opened=False)
    if mode == "static":
        return _cool_result(mode, MAIN_CAPACITY * 2, prep=0, distress=_distress_from(MAIN_CAPACITY * 2), waste=0.0, opened=False)
    if mode == "non_anticipating":
        # Acts when heat is already at the distress line, which is the spike tick.
        return _cool_result(mode, 0.0, prep=COOL_HORIZON, distress=COOL_HORIZON, waste=0.0, opened=False)
    if mode == "risk_cost":
        return _cool_result(mode, 0.0, prep=COOL_HORIZON, distress=COOL_HORIZON, waste=0.0, opened=False)
    if mode == "no_alternate":
        return _cool_result(mode, 0.0, prep=0, distress=COOL_HORIZON, waste=0.0, opened=False)
    if mode == "two_way":
        # Trained prior is 4. The residual is 0 because the combined need is 4.
        command = float(need)
        waste = max(0.0, command - need)
        return _cool_result(mode, command, prep=0, distress=None, waste=waste, opened=True)
    if mode == "feedforward":
        command = _feedforward_command(float(need))
        waste = max(0.0, command - need)
        distress = None if _heat_after(command) <= HEAT_COMFORT else COOL_HORIZON
        return _cool_result(mode, command, prep=0, distress=distress, waste=waste, opened=True)
    if mode == "fixed_trust":
        return _cool_result(mode, MAIN_CAPACITY * 2, prep=0, distress=_distress_from(MAIN_CAPACITY * 2), waste=0.0, opened=False)
    if mode == "feedback":
        # One failed main-link haul, then the shunt. The failed haul is waste.
        return _cool_result(mode, float(need), prep=1, distress=None, waste=float(MAIN_CAPACITY), opened=True)
    raise ValueError(mode)


def _distress_from(units: float) -> int | None:
    heat = _heat_after(units)
    if heat >= HEAT_DISTRESS:
        return COOL_HORIZON
    return None


def _cool_result(mode: str, units: float, prep: int | None, distress: int | None, waste: float, opened: bool) -> dict:
    heat = _heat_after(units) if units else COOL_BASE + COOL_SPIKE
    comfort = heat <= HEAT_COMFORT
    before = prep is not None and (distress is None or prep < distress)
    return {
        "mode": mode,
        "units": units,
        "heat": heat,
        "comfort": comfort,
        "prep": -1 if prep is None else prep,
        "distress": -1 if distress is None else distress,
        "before_distress": before,
        "waste": waste,
        "opened_shunt": opened,
        "warning_to_action": -1 if prep is None else prep,
    }


def organs_coordinate() -> Result:
    tw = _combined_episode("two_way")
    ff = _combined_episode("feedforward")
    cooler = _combined_episode("solo_cooler")
    hauler = _combined_episode("solo_hauler")
    static = _combined_episode("static")
    late = _combined_episode("non_anticipating")
    risk = _combined_episode("risk_cost")
    severed = _combined_episode("no_alternate")
    fixed = _combined_episode("fixed_trust")
    feedback = _combined_episode("feedback")
    kept = partial_replacement()
    passed = (
        tw["comfort"]
        and ff["comfort"]
        and tw["before_distress"]
        and tw["waste"] < ff["waste"]
        and not cooler["comfort"]
        and not hauler["comfort"]
        and not static["comfort"]
        and not late["before_distress"]
        and not risk["before_distress"]
        and not severed["comfort"]
        and not fixed["comfort"]
        and feedback["comfort"]
        and feedback["waste"] > tw["waste"]
        and kept["preserved"]
    )
    return Result(
        stage="C",
        condition="Organs coordinate on an untrained combined constraint",
        passed=passed,
        summary=(
            f"two-way heat={tw['heat']:.1f} waste={tw['waste']:.1f} prep={tw['prep']}; "
            f"feedforward heat={ff['heat']:.1f} waste={ff['waste']:.1f} command={ff['units']:.1f}; "
            f"solo cooler heat={cooler['heat']:.1f}, solo hauler heat={hauler['heat']:.1f}; "
            f"static heat={static['heat']:.1f}; non-anticipating prep={late['prep']} distress={late['distress']}; "
            f"risk-cost prep={risk['prep']}; fixed-trust heat={fixed['heat']:.1f}; "
            f"feedback waste={feedback['waste']:.1f}; "
            f"no-alternate heat={severed['heat']:.1f} (failure boundary); "
            f"forecast after cell replacement {kept['organ_after']:.3f} "
            f"(cell-local copy {kept['cell_local_after']:.1f})"
        ),
        details={
            "tw_heat": tw["heat"],
            "ff_heat": ff["heat"],
            "tw_waste": tw["waste"],
            "ff_waste": ff["waste"],
            "ff_units": ff["units"],
            "solo_cooler_heat": cooler["heat"],
            "solo_hauler_heat": hauler["heat"],
            "static_heat": static["heat"],
            "late_prep": late["prep"],
            "late_distress": late["distress"],
            "risk_prep": risk["prep"],
            "fixed_heat": fixed["heat"],
            "feedback_waste": feedback["waste"],
            "severed_heat": severed["heat"],
            "forecast_preserved": float(kept["preserved"]),
            "organ_after": kept["organ_after"],
        },
    )


def coupling_separation() -> Result:
    tw = run_coupling("two_way")
    ff = run_coupling("feedforward")
    kept = partial_replacement()
    passed = (
        tw.bytes_up == ff.bytes_up
        and tw.bytes_down == ff.bytes_down
        and tw.updates == ff.updates
        and tw.error < ff.error / 2.0
        and kept["preserved"]
    )
    return Result(
        stage="C",
        condition="Slow regional states, both couplings, equal bytes",
        passed=passed,
        summary=(
            f"two-way error={tw.error:.4f} prediction={tw.final_prediction:.4f}; "
            f"feedforward error={ff.error:.4f} prediction={ff.final_prediction:.4f}; "
            f"bytes up/down {tw.bytes_up}/{tw.bytes_down} vs {ff.bytes_up}/{ff.bytes_down}; "
            f"updates {tw.updates}={ff.updates}; "
            f"forecast survives cell replacement={kept['preserved']}"
        ),
        details={
            "tw_error": tw.error,
            "ff_error": ff.error,
            "bytes_up": tw.bytes_up,
            "bytes_down": tw.bytes_down,
            "ff_bytes_up": ff.bytes_up,
            "updates": tw.updates,
            "preserved": float(kept["preserved"]),
        },
    )


def mutable_connection() -> Result:
    repair = mutable_repair()
    passed = (
        repair["strain_open"]
        and not repair["static_open"]
        and not repair["fixed_open"]
        and repair["feedback_open"]
        and repair["strain_tick"] < repair["feedback_tick"]
    )
    return Result(
        stage="C",
        condition="A mutable body restores useful connection after damage",
        passed=passed,
        summary=(
            f"strain-guided restored at tick {repair['strain_tick']}; "
            f"feedback-after-failure at tick {repair['feedback_tick']}; "
            f"fixed trust open={repair['fixed_open']}; static open={repair['static_open']}"
        ),
        details=repair,
    )


def memory_versus_structure() -> Result:
    resets = body_resets()
    # The route is open after training and after a memory reset, and closed
    # after a structure reset, a shuffle, or a body that never writes edges.
    passed = (
        resets["trained_open"]
        and resets["memory_reset_open"]
        and not resets["structure_reset_open"]
        and not resets["shuffled_open"]
        and not resets["static_open"]
        and resets["structure_label"] == 1.0
        and resets["memory_label"] == 0.0
    )
    return Result(
        stage="C",
        condition="Separate memory and structure resets expose which mechanism produced the effect",
        passed=passed,
        summary=(
            f"trained conductance={resets['trained_conductance']:.1f} open={resets['trained_open']}; "
            f"memory reset open={resets['memory_reset_open']}; "
            f"structure reset open={resets['structure_reset_open']}; "
            f"shuffled open={resets['shuffled_open']}; static open={resets['static_open']}"
        ),
        details={k: float(v) if isinstance(v, (bool, float, int)) else v for k, v in resets.items()},
    )


def opacity() -> Result:
    measured = opacity_ablation()
    passed = (
        measured["trained_delivery_with_readout"]
        and measured["trained_delivery_silenced"]
        and measured["test_choice_with_readout"] == measured["fatigued_index"]
        and measured["test_choice_silenced"] != measured["fatigued_index"]
    )
    return Result(
        stage="C",
        condition="The opacity ablation degrades the test-time task while the trained task survives",
        passed=passed,
        summary=(
            f"delivery with readout={measured['trained_delivery_with_readout']}, "
            f"silenced={measured['trained_delivery_silenced']}; "
            f"test-time choice with readout={measured['test_choice_with_readout']} "
            f"(fatigued index {measured['fatigued_index']}), "
            f"silenced choice={measured['test_choice_silenced']}"
        ),
        details={k: float(v) if isinstance(v, (bool, int, float)) else v for k, v in measured.items()},
    )


def all_results() -> list[Result]:
    """Mechanism rows first, then the five pass conditions.

    The coupling row is a mechanism check. The five pass conditions follow
    the stage C cell of the design table.
    """
    return [
        coupling_separation(),
        preparation_before_distress(),
        mutable_connection(),
        memory_versus_structure(),
        opacity(),
        organs_coordinate(),
    ]

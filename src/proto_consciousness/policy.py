"""Hand-written policy.

One score, as the design's action-selection paragraph asks: reduction in
viability risk, expected value of information that would change the
intervention, and the cost of acting. Cost is a spend penalty that is small
when the reserve is deep and steep as the remaining cushion above the viable
floor shrinks, with a hard cliff if the spend itself would leave the viable
range.

Two questions use that state:

- ``cause``: choose among rest, a cheap internal probe, an expensive external
  or remote probe, both, a detour, and a repair.
- ``motor``: roll ``move`` against ``rest`` out to the planning depth in ``g``.
  A delayed trap is inside the rollout only when the depth reaches it.

``risk_cost_only`` adds an immediate-risk penalty on the motor score and does
not read planning depth, channel weights, or plasticity. That is the control
for "a risk cost alone".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bayes import (
    CAUSE_FATIGUE,
    CAUSE_NEITHER,
    CAUSE_OBSTRUCTION,
    N_CAUSES,
    bayes_update,
    normalized_observation_matrix,
)
from .contract import (
    ACTION_COST,
    BASAL_COST,
    BREACH_PENALTY,
    COST_WEIGHT,
    E_MIN_VIABLE,
    G_REST,
    H_PLAN,
    MOVE_COST,
    PROGRESS_BONUS,
    RISK_SCALE,
    RISK_WEIGHT,
    SCARCITY_K,
    T_MAX_VIABLE,
    T_MIN_VIABLE,
    TRAP_PENALTY,
    TRAP_STEP,
    W_CONTACT,
    W_INTERO,
    W_MESSAGE,
    WRONG_WASTE,
    planning_depth,
)
from .physics import step_heat, viable


CAUSE_ACTIONS = ("rest", "probe_int", "probe_ext", "request_remote", "probe_both", "detour", "repair")
MOTOR_ACTIONS = ("rest", "move")


@dataclass
class Forecast:
    """Cues the unit already holds. Not a view of the hidden cause."""

    task_reward: float = 1.0
    wrong_waste: float = WRONG_WASTE
    impending_unresolved_cost: float = 0.0
    question: str = "cause"  # "cause" or "motor"
    trap_active: bool = False
    trap_penalty: float = TRAP_PENALTY
    trap_step: int = TRAP_STEP
    remote_cost: float = ACTION_COST["probe_ext"]


@dataclass(frozen=True)
class Decision:
    action: str
    score: float
    scores: dict[str, float]
    margin: float
    depth: int

    def as_dict(self) -> dict[str, float]:
        return dict(self.scores)


def energy_after(energy: float, cost: float) -> float:
    return float(energy) - BASAL_COST - float(cost)


def spend_penalty(energy: float, cost: float) -> float | None:
    """Utility cost of a spend. ``None`` if the spend leaves the viable range."""
    remaining = energy_after(energy, cost)
    if remaining < E_MIN_VIABLE or remaining < 0.0:
        return None
    cushion = remaining - E_MIN_VIABLE
    factor = 1.0 + SCARCITY_K / (cushion + 0.25)
    return COST_WEIGHT * float(cost) * factor


def _fixes(action: str, cause: int) -> bool:
    if cause == CAUSE_NEITHER:
        return action == "rest"
    if cause == CAUSE_OBSTRUCTION:
        return action == "detour"
    if cause == CAUSE_FATIGUE:
        return action == "repair"
    return False


def outcome_value(
    action: str,
    cause: int,
    energy_after_spend: float,
    forecast: Forecast,
) -> float:
    fixed = _fixes(action, cause)
    e = energy_after_spend
    if not fixed:
        e = e - forecast.impending_unresolved_cost
        if e < E_MIN_VIABLE:
            return -BREACH_PENALTY
        if action == "rest":
            return 0.0
        return -forecast.wrong_waste
    if e < E_MIN_VIABLE:
        return -BREACH_PENALTY
    if action == "rest":
        return 0.0
    return forecast.task_reward


def intervention_score(
    action: str,
    posterior: np.ndarray,
    energy: float,
    forecast: Forecast,
) -> float:
    cost = ACTION_COST[action]
    penalty = spend_penalty(energy, cost)
    if penalty is None:
        return -BREACH_PENALTY
    remaining = energy_after(energy, cost)
    eu = 0.0
    for cause in range(N_CAUSES):
        p = float(posterior[cause])
        if p == 0.0:
            continue
        eu += p * outcome_value(action, cause, remaining, forecast)
    return eu - penalty


def _info_actions(action: str) -> tuple[str, ...]:
    if action == "probe_both":
        return ("probe_int", "probe_precise")
    if action == "request_remote":
        # The costly remote look uses the precise table, not the weak
        # complementary external view.
        return ("probe_precise",)
    return (action,)


def _action_cost(action: str, forecast: Forecast) -> float:
    if action == "request_remote":
        return float(forecast.remote_cost)
    if action == "probe_both":
        return ACTION_COST["probe_int"] + float(forecast.remote_cost)
    return ACTION_COST[action]


def information_score(
    action: str,
    posterior: np.ndarray,
    energy: float,
    forecast: Forecast,
    weights: np.ndarray,
) -> float:
    """Expected utility of buying this evidence and then intervening once."""
    cost = _action_cost(action, forecast)
    penalty = spend_penalty(energy, cost)
    if penalty is None:
        return -BREACH_PENALTY
    remaining = energy_after(energy, cost)
    probes = _info_actions(action)
    # Independent observations, enumerated. Two binary probes is four rows.
    symbols_mats = [normalized_observation_matrix(p) for p in probes]

    def channel_for(index: int) -> int:
        probe = probes[index]
        if probe == "probe_int":
            return W_INTERO
        if action in ("request_remote", "probe_both") and probe == "probe_precise":
            return W_MESSAGE
        return W_CONTACT

    def rec(index: int, post: np.ndarray, prob: float) -> float:
        if index == len(probes):
            best = max(
                intervention_score(a, post, remaining, forecast)
                for a in ("detour", "repair", "rest")
            )
            return prob * best
        _symbols, mat = symbols_mats[index]
        weight = float(weights[channel_for(index)])
        total = 0.0
        for row in range(mat.shape[0]):
            like = mat[row]
            p_obs = float(post @ like)
            if p_obs <= 1e-15:
                continue
            total += rec(index + 1, bayes_update(post, like, weight=weight), prob * p_obs)
        return total

    return rec(0, np.asarray(posterior, dtype=float), 1.0) - penalty


def motor_score(
    action: str,
    energy: float,
    heat: float,
    depth: int,
    forecast: Forecast,
    risk_cost_only: bool,
) -> float:
    """Roll ``action`` then the default rest policy for ``depth`` steps."""
    e = float(energy)
    t = float(heat)
    entered = False
    cost0 = MOVE_COST if action == "move" else ACTION_COST["rest"]
    for step in range(1, depth + 1):
        act = action if step == 1 else "rest"
        cost = MOVE_COST if act == "move" else ACTION_COST["rest"]
        e = e - BASAL_COST - cost
        t, _bath = step_heat(t, activity=BASAL_COST + cost, leak=0.0, exchange_in=0.0)
        if act == "move":
            entered = True
        if forecast.trap_active and entered and step == forecast.trap_step:
            e -= forecast.trap_penalty
        if not viable(e, t) or t > T_MAX_VIABLE or t < T_MIN_VIABLE:
            return -BREACH_PENALTY
    score = (PROGRESS_BONUS if action == "move" else 0.0) - 0.01 * cost0
    if risk_cost_only:
        margin = float(energy) - BASAL_COST - cost0 - E_MIN_VIABLE
        immediate = 1.0 / (1.0 + np.exp(margin / RISK_SCALE))
        score -= RISK_WEIGHT * immediate
    return float(score)


def choose(
    posterior: np.ndarray,
    energy: float,
    heat: float,
    g: np.ndarray,
    forecast: Forecast,
    *,
    risk_cost_only: bool = False,
    available: tuple[str, ...] | None = None,
    unexplained: bool = False,
) -> Decision:
    """Pick the action with the highest score. Ties break toward the earlier listed action."""
    g = np.asarray(g if g is not None else G_REST, dtype=float)
    posterior = np.asarray(posterior, dtype=float)
    depth = planning_depth(g)
    if unexplained:
        return Decision("diagnose", 0.0, {"diagnose": 0.0}, margin=1.0, depth=depth)

    if forecast.question == "motor" or forecast.trap_active:
        actions = [a for a in MOTOR_ACTIONS if available is None or a in available]
        scores = {
            a: motor_score(a, energy, heat, depth, forecast, risk_cost_only)
            for a in actions
        }
    else:
        pool = available if available is not None else CAUSE_ACTIONS
        scores = {}
        for action in pool:
            if action in ("detour", "repair", "rest"):
                scores[action] = intervention_score(action, posterior, energy, forecast)
            elif action in ("probe_int", "probe_ext", "probe_precise", "request_remote", "probe_both"):
                scores[action] = information_score(action, posterior, energy, forecast, g)
            elif action == "move":
                scores[action] = motor_score(action, energy, heat, depth, forecast, risk_cost_only)
            else:
                continue
    if not scores:
        return Decision("rest", 0.0, {}, margin=0.0, depth=depth)
    ordered = list(scores)
    best = max(ordered, key=lambda a: (scores[a], -ordered.index(a)))
    ranked = sorted(scores.values(), reverse=True)
    margin = float(ranked[0] - ranked[1]) if len(ranked) > 1 else float(ranked[0])
    return Decision(best, float(scores[best]), {k: float(v) for k, v in scores.items()}, margin, depth)

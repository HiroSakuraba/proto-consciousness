"""Experiment 3: an overnight pruning event that switches on caring for a dependent.

After Jamieson et al. (Nat Neurosci 2026, doi 10.1038/s41593-026-02522-7): juvenile mice
start caring for pups between P14 and P15. Galanin neurons of the medial preoptic area
(MPOA-Gal) are needed, but activating them at P14 does nothing. Microglia prune their
dense, immature, largely hippocampal inputs within about 12 hours (presynaptic cells per
neuron about 60 to 16; hippocampal share 25% to 4.5%), the surviving synapses mature,
synaptic drive rises while spine count falls, and the neurons retune from caregivers to
pups. Removing microglia blocks it; transient removal delays it; removal in adults does
nothing.

Model: a hub of 40 rate units (MPOA-Gal analogue) with about 60 synapses each from 62
input channels (dependent distress, caregiver supply, a slow "hippocampal" context
signal, the organism's own tiles, noise), plus a bystander hub with the same wiring.
The hub's output steers fuel to a small dependent compartment (4 cells, no supply of its
own). A microglial agent removes tagged synapses during a developmental window. Three
remodeling rules are compared: an instructive tag set by a developmental program (T), a
Hebbian correlation rule (H), and the repo's existing quiet-synapse rule (Q, after
``atlas_upgrade_study.MICROGLIA_PRUNE_TICKS``).

One tick is one hour; P10 = tick 0. Run ``python -m proto_consciousness.caregiving_onset_study``.
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .atlas_upgrade_study import MICROGLIA_PRUNE_TICKS
from .transmitter_study import ESSENTIAL

DAY = 24
P = lambda day: int(round((day - 10) * DAY))  # noqa: E731  tick of postnatal day `day`
END = P(40)

# input channels: (group, count, share of initial synapses)
GROUPS = (("dependent", 8, 0.12), ("caregiver", 8, 0.18), ("context", 6, 0.25),
          ("tiles", 24, 0.30), ("noise", 16, 0.15))
GROUP_OF = np.concatenate([[g] * n for g, n, _ in GROUPS])
N_CH = len(GROUP_OF)
HUB = 40
SYN_PER_UNIT = 60
W0 = 0.1
MATURE0 = 0.10
IMMATURE_GAIN, IMMATURE_FAIL = 0.2, 0.7
MATURE_FAIL = 0.1
MATURE_WEIGHT_GAIN = 3.0
THETA = 0.3  # hub threshold
GAIN, THETA_R, R_MAX = 2.0, 0.1, 1.0  # rescue output
TAG_PROB = {"dependent": 0.05, "caregiver": 0.8, "context": 0.8, "tiles": 0.8, "noise": 0.9}
STRONG_CONTEXT_TAG = 0.95  # sensitivity arm
REMOVE_P = 0.3  # per tick, per tagged synapse, while microglia are phagocytic
MATURE_AT = 18  # ticks after the window opens (P14.75): survivors mature once pruning is ~98% done
HEBB_WINDOW = 48
HEBB_PRUNE = 0.70
SUPPLY_RATE = 0.25  # caregiver supply pulses per tick
DEPENDENT_CELLS = 4
ORGANISM_CELLS = 48
SUPPLY_MEAN = ORGANISM_CELLS * ESSENTIAL * 1.15
TEST_TICKS = 10
TEST_DAYS = (12, 13, 14, 15, 16, 17, 18, 19, 20, 30, 40)


@dataclass
class Synapses:
    unit: np.ndarray  # hub unit (0..2*HUB-1; >= HUB are bystanders)
    pre: np.ndarray  # input channel
    w: np.ndarray
    mature: np.ndarray
    alive: np.ndarray
    tag: np.ndarray
    quiet: np.ndarray  # consecutive ticks without transmission
    active_in_window: np.ndarray


def wire(rng: np.random.Generator) -> Synapses:
    shares = np.concatenate([[s / n] * n for _, n, s in GROUPS])
    shares = shares / shares.sum()
    unit = np.repeat(np.arange(2 * HUB), SYN_PER_UNIT)
    pre = rng.choice(N_CH, size=len(unit), p=shares)
    n = len(unit)
    return Synapses(unit, pre, np.full(n, W0), rng.random(n) < MATURE0, np.ones(n, bool), np.zeros(n, bool),
                    np.zeros(n, int), np.zeros(n, bool))


@dataclass
class Config:
    rule: str = "T"  # T, H, Q
    microglia_off: tuple = ()  # (start_tick, end_tick) with microglia absent
    window_start: int = P(14.0)
    context_tag: float = TAG_PROB["context"]
    early_exposure: bool = False
    activation_day: float | None = None  # hub gain x3 during this day's test
    silence_day: float | None = None  # hub output 0 during this day's test


@dataclass
class State:
    syn: Synapses
    rng: np.random.Generator
    stock: float = 50.0
    dependent: float = 0.0
    supply_trace: float = 0.0
    hub_hist: list = field(default_factory=list)
    ch_hist: list = field(default_factory=list)


def channels(state: State, tick: int, distress: float) -> np.ndarray:
    rng = state.rng
    pulse = float(rng.random() < SUPPLY_RATE)
    state.supply_trace = 0.9 * state.supply_trace + 0.1 * pulse
    a = np.zeros(N_CH)
    g = GROUP_OF
    a[g == "dependent"] = distress + rng.normal(0, 0.1, (g == "dependent").sum())
    a[g == "caregiver"] = pulse + rng.normal(0, 0.1, (g == "caregiver").sum())
    circadian = 0.5 + 0.5 * np.sin(2 * np.pi * tick / DAY)
    a[g == "context"] = 0.5 * circadian + 2.0 * state.supply_trace + rng.normal(0, 0.05, (g == "context").sum())
    a[g == "tiles"] = 0.1 * np.abs(rng.normal(size=(g == "tiles").sum()))
    a[g == "noise"] = 0.3 * np.abs(rng.normal(size=(g == "noise").sum()))
    return np.clip(a, 0.0, None), pulse


def transmit(syn: Synapses, a: np.ndarray, rng: np.random.Generator):
    fail = np.where(syn.mature, MATURE_FAIL, IMMATURE_FAIL)
    ok = syn.alive & (rng.random(len(fail)) > fail)
    eff = np.where(syn.mature, 1.0, IMMATURE_GAIN)
    amount = a[syn.pre] * syn.w * eff * ok
    return amount, ok & (a[syn.pre] > 0.05)


def hub_inputs(syn: Synapses, amount: np.ndarray) -> np.ndarray:
    return np.bincount(syn.unit, amount, 2 * HUB)


def expected_response(syn: Synapses, a: np.ndarray) -> np.ndarray:
    """Noise-free mean hub response to an input pattern (for selectivity probes)."""
    fail = np.where(syn.mature, MATURE_FAIL, IMMATURE_FAIL)
    eff = np.where(syn.mature, 1.0, IMMATURE_GAIN)
    inp = np.bincount(syn.unit, a[syn.pre] * syn.w * eff * (1 - fail) * syn.alive, 2 * HUB)
    return np.maximum(inp - THETA, 0.0)


def rescue_amount(syn: Synapses, amount: np.ndarray, y: np.ndarray) -> float:
    gal = syn.unit < HUB
    total = amount[gal].sum()
    targeting = amount[gal & (GROUP_OF[syn.pre] == "dependent")].sum() / total if total > 0 else 0.0
    drive = y[:HUB].mean()
    return float(np.clip(GAIN * (drive - THETA_R), 0.0, R_MAX) * targeting)


def microglia_present(cfg: Config, tick: int) -> bool:
    return not (cfg.microglia_off and cfg.microglia_off[0] <= tick < cfg.microglia_off[1])


def remodel(state: State, cfg: Config, tick: int, sent_ok: np.ndarray, y: np.ndarray, a: np.ndarray) -> None:
    syn, rng = state.syn, state.rng
    syn.quiet = np.where(sent_ok, 0, syn.quiet + 1)
    here = microglia_present(cfg, tick)
    start = cfg.window_start
    if cfg.rule == "Q":
        if here:
            prune = syn.alive & (syn.quiet >= MICROGLIA_PRUNE_TICKS)
            syn.alive &= ~prune
        return
    if tick == start:
        gal = syn.unit < HUB
        if cfg.rule == "T":
            prob = np.array([TAG_PROB[g] for g in GROUP_OF])
            prob[GROUP_OF == "context"] = cfg.context_tag
            syn.tag = syn.alive & gal & (rng.random(len(syn.w)) < prob[syn.pre])
        else:  # H: low pre/post correlation over the last HEBB_WINDOW ticks, all hubs
            H = np.array(state.hub_hist[-HEBB_WINDOW:])  # ticks x units
            C = np.array(state.ch_hist[-HEBB_WINDOW:])  # ticks x channels
            Hc, Cc = H - H.mean(0), C - C.mean(0)
            denom = np.outer(np.sqrt((Hc ** 2).sum(0)), np.sqrt((Cc ** 2).sum(0)))
            corr = np.where(denom > 1e-12, (Hc.T @ Cc) / np.maximum(denom, 1e-12), 0.0)  # units x channels
            r = corr[syn.unit, syn.pre]
            cut = np.quantile(r[syn.alive], HEBB_PRUNE)
            syn.tag = syn.alive & (r < cut)
    window = start <= tick < start + MATURE_AT
    if window:
        syn.active_in_window |= sent_ok
    phagocytic = here and (start + DAY // 4) <= tick < (start + DAY + DAY // 2)
    if phagocytic:
        remove = syn.tag & syn.alive & (rng.random(len(syn.w)) < REMOVE_P)
        syn.alive &= ~remove
    if here and tick == start + MATURE_AT:  # late window: untagged survivors that were used mature
        grow = syn.alive & ~syn.tag & ~syn.mature & syn.active_in_window
        if cfg.rule == "T":
            grow &= syn.unit < HUB
        syn.mature |= grow
        syn.w = np.where(grow, syn.w * MATURE_WEIGHT_GAIN, syn.w)


def step(state: State, cfg: Config, tick: int, *, dependent: bool, test_mod: str | None = None) -> dict:
    distress = 0.0
    if dependent:
        need = DEPENDENT_CELLS * ESSENTIAL
        served = min(need, state.dependent)
        distress = 1.0 - served / need
    a, pulse = channels(state, tick, distress)
    amount, sent_ok = transmit(state.syn, a, state.rng)
    y = np.maximum(hub_inputs(state.syn, amount) - THETA, 0.0)
    if test_mod == "activate":
        y[:HUB] *= 3.0
    if test_mod == "silence":
        y[:HUB] = 0.0
    give = rescue_amount(state.syn, amount, y) if dependent else 0.0
    give = min(give, max(state.stock, 0.0))
    state.stock += SUPPLY_MEAN * (0.5 + pulse * 2.0) - ORGANISM_CELLS * ESSENTIAL - give
    own_served = 1.0 if state.stock >= 0 else 0.0
    state.stock = max(state.stock, 0.0)
    out = {"distress": distress, "rescue": give, "own_served": own_served, "hub_activity": float(y[:HUB].mean())}
    if dependent:
        state.dependent += give
        need = DEPENDENT_CELLS * ESSENTIAL
        out["dependent_served"] = min(need, state.dependent) / need
        state.dependent = max(state.dependent - need, 0.0)
    if test_mod is None:
        state.hub_hist.append(y.copy())
        state.ch_hist.append(a.copy())
        if len(state.hub_hist) > HEBB_WINDOW:
            state.hub_hist.pop(0)
            state.ch_hist.pop(0)
        remodel(state, cfg, tick, sent_ok, y, a)
    out["events"] = np.bincount(state.syn.unit[sent_ok], minlength=2 * HUB)
    out["event_size"] = float(amount[sent_ok].mean()) if sent_ok.any() else 0.0
    return out


def wiring(syn: Synapses, bystander: bool = False) -> dict:
    sel = (syn.unit >= HUB) if bystander else (syn.unit < HUB)
    alive = syn.alive & sel
    groups = GROUP_OF[syn.pre]
    n = alive.sum()
    return {"convergence": float(n / HUB), "context_share": float((alive & (groups == "context")).sum() / max(n, 1)),
            "dependent_share": float((alive & (groups == "dependent")).sum() / max(n, 1)),
            "mature_fraction": float((alive & syn.mature).sum() / max(n, 1))}


def selectivity(syn: Synapses) -> float:
    dep = np.where(GROUP_OF == "dependent", 1.0, 0.0)
    care = np.where(GROUP_OF == "caregiver", 1.0, 0.0) + np.where(GROUP_OF == "context", 0.7, 0.0)
    r_dep = expected_response(syn, dep)[:HUB].mean()
    r_care = expected_response(syn, care)[:HUB].mean()
    return float((r_dep - r_care) / (r_dep + r_care)) if (r_dep + r_care) > 0 else 0.0


def test(state: State, cfg: Config, day: float) -> dict:
    """Ten ticks with a starving dependent attached, on a copy of the animal."""
    probe = copy.deepcopy(state)
    probe.dependent = 0.0
    mod = "activate" if cfg.activation_day == day else ("silence" if cfg.silence_day == day else None)
    rows = [step(probe, cfg, P(day) + k, dependent=True, test_mod=mod or "test") for k in range(TEST_TICKS)]
    # Baseline without a dependent: three consecutive ticks from one copy, so each sample
    # gets its own supply pulse, input noise and transmission failures.
    base = copy.deepcopy(state)
    base_rows = [step(base, cfg, P(day) + k, dependent=False, test_mod="test") for k in range(3)]
    ev = np.mean([r["events"] for r in base_rows], axis=0)
    return {"day": day, "rescue": float(np.mean([r["rescue"] for r in rows[2:]])),
            "dependent_served": float(np.mean([r["dependent_served"] for r in rows[2:]])),
            "hub_activity": float(np.mean([r["hub_activity"] for r in rows])),  # mean Gal-hub output
            "tsi": selectivity(state.syn), "events_gal": float(ev[:HUB].mean()),
            "events_bystander": float(ev[HUB:].mean()),
            "event_size": float(np.mean([r["event_size"] for r in base_rows])),
            **{f"gal_{k}": v for k, v in wiring(state.syn).items()},
            **{f"bystander_{k}": v for k, v in wiring(state.syn, True).items()}}


ARMS = {
    "normal": Config(),
    "chronic_ablation": Config(microglia_off=(P(11), END + 1)),
    "transient_ablation": Config(microglia_off=(P(13), P(18)), window_start=P(18)),
    "adult_ablation": Config(microglia_off=(P(30), END + 1)),
    "early_activation": Config(activation_day=14),
    "hub_silenced": Config(silence_day=15),
    "early_exposure_T": Config(early_exposure=True),
    "rule_H": Config(rule="H"),
    "early_exposure_H": Config(rule="H", early_exposure=True),
    "rule_Q": Config(rule="Q"),
    "strong_context_tag": Config(context_tag=STRONG_CONTEXT_TAG),
}


def run(arm: str, seed: int) -> dict:
    cfg = ARMS[arm]
    rng = np.random.default_rng(seed)
    state = State(wire(rng), rng)
    tests = []
    for tick in range(END + 1):
        day = 10 + tick / DAY
        if tick % DAY == 0 and int(day) in TEST_DAYS:
            tests.append(test(state, cfg, int(day)))
        step(state, cfg, tick, dependent=cfg.early_exposure)
    return {"arm": arm, "seed": seed, "tests": tests}


def onset_day(tests: list[dict], level: float) -> float | None:
    for t in tests:
        if t["rescue"] >= level:
            return t["day"]
    return None


def summarise(rows: list[dict]) -> dict:
    out = {}
    adult = np.mean([next(t for t in r["tests"] if t["day"] == 40)["rescue"] for r in rows if r["arm"] == "normal"])
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        days = [t["day"] for t in sub[0]["tests"]]
        per_day = {}
        for i, d in enumerate(days):
            ts = [r["tests"][i] for r in sub]
            per_day[str(d)] = {k: float(np.mean([t[k] for t in ts])) for k in ts[0] if k != "day"}
        onsets = [onset_day(r["tests"], 0.5 * adult) for r in sub]
        out[arm] = {"seeds": len(sub), "by_day": per_day,
                    "onset_day_median": float(np.median([o for o in onsets if o is not None])) if any(
                        o is not None for o in onsets) else None,
                    "onset_reached": f"{sum(o is not None for o in onsets)}/{len(onsets)}"}
    out["adult_rescue_normal"] = float(adult)
    return out


def _boot(values, samples: int = 2000, seed: int = 64249) -> list[float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    means = np.sort([rng.choice(v, len(v)).mean() for _ in range(samples)])
    return [float(means[int(0.025 * samples)]), float(means[int(0.975 * samples)])]


def score_predictions(rows: list[dict]) -> dict:
    """Pre-registered predictions in the shared comparison format (design Appendix B)."""
    def per(arm, day, key="rescue"):
        return np.array([next(t for t in r["tests"] if t["day"] == day)[key] for r in rows if r["arm"] == arm])

    adult = per("normal", 40).mean()
    step = per("normal", 15) - per("normal", 14)
    flip = (per("normal", 14, "tsi") < 0) & (per("normal", 15, "tsi") > 0)
    p31 = bool(per("normal", 14).max() < 0.25 * adult and per("normal", 15).min() > 0.5 * adult and flip.all())
    conv = per("normal", 15, "gal_convergence")
    ctx = per("normal", 15, "gal_context_share")
    ev = per("normal", 15, "events_gal") - per("normal", 14, "events_gal")
    size = per("normal", 15, "event_size") / per("normal", 14, "event_size")
    byst = per("normal", 15, "bystander_convergence") - per("normal", 14, "bystander_convergence")
    p32_parts = {"convergence_near_15": bool(10 <= conv.mean() <= 20), "context_near_5pct": bool(ctx.mean() <= 0.08),
                 "event_frequency_rises": bool(ev.mean() > 0), "event_size_unchanged": bool(0.8 <= size.mean() <= 1.25),
                 "bystander_unchanged": bool(np.all(byst == 0))}
    p33_parts = {
        "chronic_never": bool(max(per("chronic_ablation", d).max() for d in TEST_DAYS) < 0.5 * adult),
        "transient_late": bool(per("transient_ablation", 15).mean() < 0.25 * adult
                               and per("transient_ablation", 19).mean() > 0.5 * adult
                               and per("transient_ablation", 40).mean() > 0.8 * adult),
        "adult_no_effect": bool(abs(per("adult_ablation", 40).mean() - adult) < 0.1 * adult),
        "activation_raises_hub_activity": bool(per("early_activation", 14, "hub_activity").mean()
                                               > 1.5 * per("normal", 14, "hub_activity").mean()),
        "activation_no_rescue": bool(per("early_activation", 14).mean() < 0.5 * adult),
        "silenced_none": bool(per("hub_silenced", 15).max() == 0.0),
    }
    onset_t = [onset_day(r["tests"], 0.5 * adult) for r in rows if r["arm"] == "early_exposure_T"]
    onset_h = [onset_day(r["tests"], 0.5 * adult) for r in rows if r["arm"] == "early_exposure_H"]
    p34_parts = {"T_unmoved": bool(all(o == 15 for o in onset_t)), "H_moved": bool(any(o is not None for o in onset_h))}
    p35_parts = {"H_caregiver_tuned": bool(per("rule_H", 20, "tsi").mean() < 0),
                 "Q_no_onset": bool(max(per("rule_Q", d).max() for d in TEST_DAYS) < 0.5 * adult)}
    return {
        "P3.1": {"estimate": float(step.mean()), "interval_95": _boot(step), "pass": p31,
                 "note": "P15 minus P14 rescue; pass = step plus TSI flip in every animal"},
        "P3.2": {"estimate": {"convergence": float(conv.mean()), "context_share": float(ctx.mean()),
                              "event_frequency_change": float(ev.mean()), "event_size_ratio": float(size.mean())},
                 "interval_95": {"convergence": _boot(conv), "context_share": _boot(ctx)},
                 "parts": p32_parts, "pass": all(p32_parts.values())},
        "P3.3": {"estimate": {k: v for k, v in p33_parts.items()}, "parts": p33_parts, "pass": all(p33_parts.values())},
        "P3.4": {"estimate": {"onset_T_exposed": onset_t[:1], "onset_H_exposed_any": p34_parts["H_moved"]},
                 "parts": p34_parts, "pass": all(p34_parts.values())},
        "P3.5": {"estimate": {"H_tsi_P20": float(per("rule_H", 20, "tsi").mean()),
                              "Q_convergence_P20": float(per("rule_Q", 20, "gal_convergence").mean())},
                 "parts": p35_parts, "pass": all(p35_parts.values())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    jobs = [(arm, 30_000 + s) for arm in ARMS for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_job, jobs, chunksize=1))
    print(json.dumps({"predictions": score_predictions(rows), "summary": summarise(rows), "rows": rows}, default=float))


def _job(args):
    return run(*args)


if __name__ == "__main__":
    main()

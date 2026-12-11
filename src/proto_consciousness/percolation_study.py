"""Experiment 1: percolation of the body's communication network.

After Nayak et al. (bioRxiv 10.64898/2026.11.17.767171): DNA-damaged epithelial cells
scattered among healthy ones insulate them, tissue-wide ERK waves vanish, and as
healthy cells eliminate the damaged ones the healthy network percolates and the waves
return; the mode of elimination switches with topology.

Here "mute" cells are scattered through the bioelectric organism
(``bioelectric_study``). Mute cells are alive, never become head, and make no polarity
signal. Two kinds:

* insulator: every junction touching the cell is blocked;
* shunt: junctions stay open, but the cell is unresponsive (expression clamped, leak
  x4) and destroys the polarity signal at the head rate.

Holes (removed cells) are the inert control.

Phase A sweeps the healthy fraction phi and asks whether the body's long-range pattern
(the polarity gradient, direction reading, and one-headed regeneration) collapses at a
threshold, and whether that threshold is ordinary site percolation. Phase B starts at
phi = 0.5 and lets healthy cells eliminate mute ones by invasion, squeezing, a
topology-switched combination, or both, tracking when the pattern recovers.

Run ``python -m proto_consciousness.percolation_study --phase a`` (or ``b``).
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import bioelectric_study as bs

SHEET2048 = bs.Plan("sheet2048", 64, 32, 8, (16, 48))
PLANS = {"sheet512": bs.PLANS["sheet512"], "sheet2048": SHEET2048}

PHIS = (1.00, 0.90, 0.80, 0.75, 0.70, 0.66, 0.62, 0.59, 0.56, 0.52, 0.48, 0.40)
SITE_PERCOLATION = 0.5927  # square lattice, 4-neighbour site percolation threshold
SHUNT_LEAK = 4.0
PROBE_CURRENT = bs.PROBE_CURRENT

# Pass levels that turn continuous readouts into "functional or not" per animal
# (set with the implementation, before the sweep was run).
FIDELITY_OK = 0.8  # Spearman rho of signal against column
DIRECTION_OK = 0.8  # fraction of outer-third cells reading the correct direction

# Phase B elimination defaults (design document, section 2.3)
LAMBDA_INV = 0.01  # per hour, scaled by healthy neighbours / 4
LAMBDA_SQ = 0.04  # per hour, needs >= 3 healthy neighbours
COST_INV = 0.6  # x ESSENTIAL, one attacker
COST_SQ = 0.15  # x ESSENTIAL, shared by the encirclers
ATTACK_POWER = 0.95  # attacker pump power needed (the "ERK" gate)
PHASE_B_DAYS = 30
CHECKPOINTS = (0, 5, 10, 20, 30)


# --------------------------------------------------------------------------------------
# placing mute cells
# --------------------------------------------------------------------------------------
def _neighbours(plan: bs.Plan) -> list[list[int]]:
    w, h = plan.width, plan.height
    out = []
    for i in range(w * h):
        x, y = i % w, i // w
        out.append([j for j, ok in ((i - 1, x > 0), (i + 1, x < w - 1), (i - w, y > 0), (i + w, y < h - 1)) if ok])
    return out


def _smooth_field(plan: bs.Plan, rng: np.random.Generator, length: float = 2.0) -> np.ndarray:
    field = rng.normal(size=(plan.height, plan.width))
    radius = int(3 * length)
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / length) ** 2)
    k /= k.sum()
    pad = np.pad(field, radius, mode="wrap")
    rows = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, pad)
    both = np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, rows)
    return both.ravel()


def place_mute(plan: bs.Plan, phi: float, seed: int, placement: str) -> np.ndarray:
    """Boolean mask of mute cells; the head cap is always healthy."""
    n = plan.width * plan.height
    cols = np.arange(n) % plan.width
    eligible = np.where(cols >= plan.head_cols)[0]
    count = int(round((1.0 - phi) * len(eligible)))
    rng = np.random.default_rng(10_000 + seed)
    mute = np.zeros(n, dtype=bool)
    if count == 0:
        return mute
    if placement == "random":
        mute[rng.choice(eligible, size=count, replace=False)] = True
    elif placement == "clustered":
        field = _smooth_field(plan, rng)
        mute[eligible[np.argsort(field[eligible])[:count]]] = True
    else:
        raise ValueError(placement)
    return mute


def apply_mute(tissue, mute: np.ndarray, variant: str) -> None:
    """Make the masked cells mute (insulator or shunt) or remove them (hole)."""
    if variant == "hole":
        tissue.alive = tissue.alive & ~mute
        return
    tissue.source_scale = np.where(mute, 0.0, 1.0)
    tissue.x_clamp = np.where(mute, tissue.p.x_hi, np.nan)
    if variant == "insulator":
        touching = mute[tissue.edges[:, 0]] | mute[tissue.edges[:, 1]]
        tissue.junction = np.where(touching, 0.0, tissue.junction)
    elif variant == "shunt":
        tissue.g_leak_scale = np.where(mute, SHUNT_LEAK, 1.0)
        tissue.sink_rate = np.where(mute, tissue.p.k_head_h, 0.0)
    else:
        raise ValueError(variant)


# --------------------------------------------------------------------------------------
# readouts
# --------------------------------------------------------------------------------------
def healthy_clusters(plan: bs.Plan, healthy: np.ndarray) -> tuple[bool, float]:
    """(does a healthy cluster span head column to tail column, largest cluster share)."""
    nb = _neighbours(plan)
    label = -np.ones(len(healthy), dtype=int)
    sizes, spans = [], []
    cols = np.arange(len(healthy)) % plan.width
    for start in np.where(healthy)[0]:
        if label[start] >= 0:
            continue
        k = len(sizes)
        label[start] = k
        queue, members = deque([start]), [start]
        while queue:
            i = queue.popleft()
            for j in nb[i]:
                if healthy[j] and label[j] < 0:
                    label[j] = k
                    queue.append(j)
                    members.append(j)
        c = cols[members]
        sizes.append(len(members))
        spans.append(c.min() == 0 and c.max() == plan.width - 1)
    if not sizes:
        return False, 0.0
    return bool(any(spans)), max(sizes) / int(healthy.sum())


def rank_average(x: np.ndarray) -> np.ndarray:
    """Ranks with ties given their average rank (as Spearman's correlation requires)."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, ranks)
    return sums[inverse] / counts[inverse]


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(rank_average(a), rank_average(b))[0, 1])


def _view_without(body: bs.Body, mute: np.ndarray) -> bs.Body:
    """A copy whose morphology ignores mute cells (they cannot form heads)."""
    view = body.copy()
    view.tissue.alive = view.tissue.alive & ~mute
    return view


def readouts(body: bs.Body, mute: np.ndarray) -> dict:
    t, plan = body.tissue, body.plan
    cols = body.cols
    healthy = t.alive & ~mute
    spans, largest = healthy_clusters(plan, healthy)
    trunk = healthy & (cols >= plan.head_cols)
    fidelity = _spearman(cols[trunk], t.s[trunk])
    ratio = t.s / np.maximum(t.r, 1e-9)
    third = plan.width / 3.0
    front = trunk & (cols < third)
    back = trunk & (cols >= 2 * third)
    correct = np.concatenate([ratio[front] < 1.0, ratio[back] > 1.0])
    direction = float(correct.mean()) if len(correct) else 0.0
    return {"spans": spans, "largest_cluster": largest, "fidelity": fidelity, "direction": direction}


def voltage_reach(body: bs.Body, mute: np.ndarray) -> int:
    t, plan = body.tissue, body.plan
    w = plan.width
    cols, rows = body.cols, np.arange(t.n) // w
    centre = (plan.height // 2) * w + w // 2
    healthy = np.where(t.alive & ~mute)[0]
    pick = healthy[np.argmin(np.abs(cols[healthy] - cols[centre]) + np.abs(rows[healthy] - rows[centre]))]
    ref = body.copy()
    ref.tissue.relax(ref.atp(), 0.0, steps=1200)
    probe = body.copy()
    extra = np.zeros(t.n)
    extra[pick] = PROBE_CURRENT
    probe.tissue.relax(probe.atp(), extra, steps=1200)
    return int((np.abs(probe.tissue.v - ref.tissue.v) > 1.0).sum())


def regenerate_label(body: bs.Body, mute: np.ndarray) -> str:
    grown = bs.regenerate(bs.cut(body, body.plan.cut))
    return bs.morphology(_view_without(grown, mute))["label"]


# --------------------------------------------------------------------------------------
# phase A
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Trial:
    plan: str
    phi: float
    placement: str
    variant: str
    seed: int


def run_trial(trial: Trial) -> dict:
    plan = PLANS[trial.plan]
    mute = place_mute(plan, trial.phi, trial.seed, trial.placement)
    body = bs.new_body(plan, trial.seed, setup=lambda t: apply_mute(t, mute, trial.variant))
    out = {"plan": trial.plan, "phi": trial.phi, "placement": trial.placement, "variant": trial.variant,
           "seed": trial.seed, "intact": bs.morphology(_view_without(body, mute))["label"]}
    out.update(readouts(body, mute))
    out["voltage_reach"] = voltage_reach(body, mute)
    out["regeneration"] = regenerate_label(body, mute)
    return out


def fit_threshold(phis: np.ndarray, ok: np.ndarray, *, boot: int = 400, seed: int = 7) -> dict:
    """Maximum-likelihood logistic fit p(ok) = 1 / (1 + exp(-(phi - mid) / width)), with a
    bootstrap over animals within each phi."""
    mids = np.linspace(0.30, 1.00, 141)
    widths = np.geomspace(0.004, 0.25, 40)

    def best(p, o):
        z = (p[None, None, :] - mids[:, None, None]) / widths[None, :, None]
        q = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1 - 1e-6)
        ll = (o * np.log(q) + (1 - o) * np.log(1 - q)).sum(axis=2)
        i, j = np.unravel_index(np.argmax(ll), ll.shape)
        return mids[i], widths[j]

    mid, width = best(phis, ok.astype(float))
    rng = np.random.default_rng(seed)
    groups = [np.where(phis == v)[0] for v in np.unique(phis)]
    samples = []
    for _ in range(boot):
        idx = np.concatenate([rng.choice(g, size=len(g)) for g in groups])
        samples.append(best(phis[idx], ok[idx].astype(float)))
    mids_b = np.array([m for m, _ in samples])
    widths_b = np.array([w for _, w in samples])
    return {"midpoint": float(mid), "midpoint_95": [float(np.quantile(mids_b, 0.025)), float(np.quantile(mids_b, 0.975))],
            "width": float(width), "width_95": [float(np.quantile(widths_b, 0.025)), float(np.quantile(widths_b, 0.975))]}


def summarize_a(rows: list[dict]) -> dict:
    out = {}
    keys = sorted({(r["plan"], r["placement"], r["variant"]) for r in rows})
    for plan, placement, variant in keys:
        sub = [r for r in rows if (r["plan"], r["placement"], r["variant"]) == (plan, placement, variant)]
        phis = np.array([r["phi"] for r in sub])
        curves = {}
        for phi in sorted(set(phis), reverse=True):
            rr = [r for r in sub if r["phi"] == phi]
            labels = [r["regeneration"] for r in rr]
            curves[f"{phi:.2f}"] = {
                "spans": float(np.mean([r["spans"] for r in rr])),
                "largest_cluster": float(np.mean([r["largest_cluster"] for r in rr])),
                "fidelity": float(np.mean([r["fidelity"] for r in rr])),
                "direction": float(np.mean([r["direction"] for r in rr])),
                "voltage_reach": float(np.mean([r["voltage_reach"] for r in rr])),
                "one_head": labels.count("one_head") / len(labels),
                "two_heads": labels.count("two_heads") / len(labels),
                "regeneration": {k: labels.count(k) for k in sorted(set(labels))},
                "intact_one_head": float(np.mean([r["intact"] == "one_head" for r in rr])),
                "animals": len(rr),
            }
        thresholds = {
            "spanning": fit_threshold(phis, np.array([r["spans"] for r in sub])),
            "fidelity": fit_threshold(phis, np.array([r["fidelity"] >= FIDELITY_OK for r in sub])),
            "direction": fit_threshold(phis, np.array([r["direction"] >= DIRECTION_OK for r in sub])),
            "one_head": fit_threshold(phis, np.array([r["regeneration"] == "one_head" for r in sub])),
        }
        out[f"{plan}/{placement}/{variant}"] = {"curves": curves, "thresholds": thresholds}
    return out


def phase_a(plans=("sheet512", "sheet2048"), seeds=None, placements=("random", "clustered"),
            variants=("insulator", "shunt", "hole"), phis=PHIS, workers: int = 2) -> dict:
    seeds = seeds or {"sheet512": 20, "sheet2048": 10}
    trials = []
    for plan in plans:
        for placement in placements:
            for variant in variants:
                if variant == "hole" and placement == "clustered":
                    continue  # holes are the inert control on random placement only
                if plan == "sheet2048" and (variant == "hole" or placement == "clustered"):
                    continue  # the large sheet is for finite-size scaling of the main arms only
                for phi in phis:
                    trials += [Trial(plan, phi, placement, variant, 30_000 + s) for s in range(seeds[plan])]
    trials.sort(key=lambda t: t.plan == "sheet2048", reverse=True)  # big ones first for load balance
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(run_trial, trials, chunksize=1))
    else:
        rows = [run_trial(t) for t in trials]
    return {"rows": rows, "summary": summarize_a(rows)}


# --------------------------------------------------------------------------------------
# phase B
# --------------------------------------------------------------------------------------
def _clear_mute(tissue, cell: int, attacker: int, mute: np.ndarray, nb: list[list[int]]) -> None:
    mute[cell] = False
    for name in ("v", "x", "s", "r", "c"):
        getattr(tissue, name)[cell] = getattr(tissue, name)[attacker]
    tissue.source_scale[cell] = 1.0
    tissue.sink_rate[cell] = 0.0
    tissue.g_leak_scale[cell] = 1.0
    tissue.x_clamp[cell] = np.nan
    touching = (tissue.edges[:, 0] == cell) | (tissue.edges[:, 1] == cell)
    other = np.where(tissue.edges[:, 0] == cell, tissue.edges[:, 1], tissue.edges[:, 0])
    tissue.junction = np.where(touching & ~mute[other], 1.0, tissue.junction)


def phase_b_run(args: tuple) -> dict:
    variant, rule, seed, scale_inv, scale_sq = args
    plan = PLANS["sheet512"]
    rng = np.random.default_rng(50_000 + seed)
    mute = place_mute(plan, 0.50, seed, "random")
    body = bs.new_body(plan, seed, setup=lambda t: apply_mute(t, mute, variant))
    t = body.tissue
    nb = _neighbours(plan)
    spent = 0.0
    events = {"invasion": 0, "squeezing": 0}
    t_percolate = None
    track = []
    for hour in range(PHASE_B_DAYS * 24 + 1):
        if hour % 24 == 0 and hour // 24 in CHECKPOINTS:
            r = readouts(body, mute)
            track.append({"day": hour // 24, "phi": float(1 - mute[body.cols >= plan.head_cols].mean()), **r,
                          "regeneration": regenerate_label(body, mute)})
        if hour == PHASE_B_DAYS * 24:
            break
        body.fuel[:] = bs.NORMAL_FUEL
        healthy = t.alive & ~mute
        spans, _ = healthy_clusters(plan, healthy)
        if spans and t_percolate is None:
            t_percolate = hour / 24.0
        mode_inv = rule in ("invasion", "mixed") or (rule == "switched" and not spans)
        mode_sq = rule in ("squeezing", "mixed") or (rule == "switched" and spans)
        power = body.atp()
        ready = healthy & (power >= ATTACK_POWER)
        for cell in rng.permutation(np.where(mute)[0]):
            if not mute[cell]:
                continue
            attackers = [j for j in nb[cell] if ready[j]]
            h = sum(1 for j in nb[cell] if healthy[j])
            donor = None
            if mode_sq and h >= 3 and len(attackers) >= 3 and rng.random() < LAMBDA_SQ * scale_sq:
                share = COST_SQ * bs.ESSENTIAL / len(attackers)
                for j in attackers:
                    body.fuel[j] -= share
                spent += COST_SQ * bs.ESSENTIAL
                events["squeezing"] += 1
                donor = attackers[rng.integers(len(attackers))]  # one encircler divides into the space
            elif mode_inv and attackers and rng.random() < LAMBDA_INV * scale_inv * h / 4.0:
                donor = attackers[rng.integers(len(attackers))]
                body.fuel[donor] -= COST_INV * bs.ESSENTIAL
                spent += COST_INV * bs.ESSENTIAL
                events["invasion"] += 1
            if donor is not None:
                _clear_mute(t, cell, donor, mute, nb)
                healthy[cell] = True
        body.step(1)
    return {"variant": variant, "rule": rule, "seed": seed, "scale_inv": scale_inv, "scale_sq": scale_sq,
            "t_percolate": t_percolate, "fuel_spent": spent, "events": events, "track": track}


def phase_b(seeds: int = 12, variants=("insulator", "shunt"),
            rules=("invasion", "squeezing", "switched", "mixed"), workers: int = 2,
            sensitivity: bool = True) -> dict:
    jobs = [(v, r, 30_000 + s, 1.0, 1.0) for v in variants for r in rules for s in range(seeds)]
    if sensitivity:
        for si, sq in ((0.5, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0)):
            jobs += [("insulator", "switched", 30_000 + s, si, sq) for s in range(seeds)]
            jobs += [("insulator", "invasion", 30_000 + s, si, sq) for s in range(seeds)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(phase_b_run, jobs, chunksize=1))
    else:
        rows = [phase_b_run(j) for j in jobs]
    summary = {}
    for key in sorted({(r["variant"], r["rule"], r["scale_inv"], r["scale_sq"]) for r in rows}):
        sub = [r for r in rows if (r["variant"], r["rule"], r["scale_inv"], r["scale_sq"]) == key]
        perc = [r["t_percolate"] for r in sub if r["t_percolate"] is not None]
        by_day = {}
        for day in CHECKPOINTS:
            pts = [next(x for x in r["track"] if x["day"] == day) for r in sub]
            by_day[str(day)] = {"phi": float(np.mean([p["phi"] for p in pts])),
                                "spans": float(np.mean([p["spans"] for p in pts])),
                                "fidelity": float(np.mean([p["fidelity"] for p in pts])),
                                "direction": float(np.mean([p["direction"] for p in pts])),
                                "one_head": float(np.mean([p["regeneration"] == "one_head" for p in pts])),
                                "two_heads": float(np.mean([p["regeneration"] == "two_heads" for p in pts]))}
        summary["/".join(map(str, key))] = {
            "percolated": f"{len(perc)}/{len(sub)}",
            "t_percolate_days": float(np.mean(perc)) if perc else None,
            "fuel_spent": float(np.mean([r["fuel_spent"] for r in sub])),
            "invasions": float(np.mean([r["events"]["invasion"] for r in sub])),
            "squeezes": float(np.mean([r["events"]["squeezing"] for r in sub])),
            "by_day": by_day,
        }
    return {"rows": rows, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase", choices=("a", "b"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="small run for checking the pipeline")
    args = parser.parse_args()
    if args.phase == "a":
        if args.quick:
            res = phase_a(plans=("sheet512",), seeds={"sheet512": 2}, phis=(1.0, 0.6, 0.4), workers=args.workers)
        else:
            res = phase_a(workers=args.workers)
    else:
        res = phase_b(seeds=2 if args.quick else 12, workers=args.workers, sensitivity=not args.quick)
    if not args.quick:
        res["predictions"] = score_phase_a(res["summary"]) if args.phase == "a" else score_phase_b(res)
    print(json.dumps(res, default=float))



# --------------------------------------------------------------------------------------
# pre-registered predictions (design sections 2.2-2.3), shared comparison format
# --------------------------------------------------------------------------------------
def score_phase_a(summary: dict) -> dict:
    def th(key, measure):
        return summary[key]["thresholds"][measure]

    r512, r2048 = "sheet512/random/insulator", "sheet2048/random/insulator"
    span = th(r512, "spanning")
    lo, hi = span["midpoint_95"]
    p11 = {"midpoint_overlaps_0.55_0.65": bool(lo <= 0.65 and hi >= 0.55),
           "steeper_on_2048": bool(th(r2048, "spanning")["width"] < span["width"])}
    p12 = {m: bool(th(r512, m)["midpoint"] >= span["midpoint"]) for m in ("fidelity", "direction", "one_head")}
    below = [v for k, v in summary[r512]["curves"].items() if float(k) <= 0.52]
    two = float(np.mean([c["two_heads"] for c in below]))
    none = float(np.mean([c["regeneration"].get("headless", 0) / c["animals"] for c in below]))
    shunt = "sheet512/random/shunt"
    p14 = {m: bool(th(shunt, m)["midpoint"] > th(r512, m)["midpoint"]) for m in ("fidelity", "one_head")}
    clus = "sheet512/clustered/insulator"
    p15 = bool(th(clus, "spanning")["midpoint"] < span["midpoint"])
    c = summary[r512]["curves"]
    reach_ratio = c["0.52"]["voltage_reach"] / max(c["1.00"]["voltage_reach"], 1e-9)
    hole = "sheet512/random/hole"
    return {
        "P1.1": {"estimate": {"midpoint_512": span["midpoint"], "width_512": span["width"],
                              "width_2048": th(r2048, "spanning")["width"], "site_percolation": SITE_PERCOLATION},
                 "interval_95": {"midpoint_512": span["midpoint_95"], "width_512": span["width_95"],
                                 "width_2048": th(r2048, "spanning")["width_95"]}, "parts": p11, "pass": all(p11.values())},
        "P1.2": {"estimate": {m: th(r512, m)["midpoint"] for m in ("spanning", "fidelity", "direction", "one_head")},
                 "interval_95": {m: th(r512, m)["midpoint_95"] for m in ("spanning", "fidelity", "direction", "one_head")},
                 "parts": p12, "pass": all(p12.values())},
        "P1.3": {"estimate": {"two_heads_below_0.52": two, "headless_below_0.52": none}, "pass": bool(two > none)},
        "P1.4": {"estimate": {m: [th(r512, m)["midpoint"], th(shunt, m)["midpoint"]] for m in ("fidelity", "one_head")},
                 "note": "[insulator, shunt] midpoints", "parts": p14, "pass": all(p14.values())},
        "P1.5": {"estimate": {"random": span["midpoint"], "clustered": th(clus, "spanning")["midpoint"]}, "pass": p15},
        "P1.6": {"estimate": {"reach_ratio_0.52_vs_1.00": float(reach_ratio)}, "pass": bool(reach_ratio >= 0.7)},
        "control_hole_equals_insulator": {"estimate": {
            "one_head_midpoints": [th(r512, "one_head")["midpoint"], th(hole, "one_head")["midpoint"]]},
            "pass": bool(abs(th(r512, "one_head")["midpoint"] - th(hole, "one_head")["midpoint"]) < 0.03)},
    }


def score_phase_b(res: dict) -> dict:
    rows = [r for r in res["rows"] if r["scale_inv"] == 1.0 and r["scale_sq"] == 1.0]
    before, after = [], []
    for r in rows:
        tp = r["t_percolate"]
        for pt in r["track"]:
            ok = pt["regeneration"] == "one_head"
            if not pt["spans"]:
                before.append(ok)
            elif tp is not None and pt["day"] >= tp + 5:
                after.append(ok)
    S = res["summary"]

    def get(variant, rule, key):
        return S[f"{variant}/{rule}/1.0/1.0"][key]

    def frac(s):
        a, b = s.split("/")
        return int(a) / int(b)

    p18 = {v: {"squeeze_stalls": frac(get(v, "squeezing", "percolated")) < frac(get(v, "invasion", "percolated")),
               "invasion_most_fuel": get(v, "invasion", "fuel_spent") >= max(get(v, r, "fuel_spent") for r in ("squeezing", "switched", "mixed"))}
           for v in ("insulator", "shunt")}
    p19 = {}
    for v in ("insulator", "shunt"):
        ti, ts = get(v, "invasion", "t_percolate_days"), get(v, "switched", "t_percolate_days")
        p19[v] = {"as_fast": bool(ti is not None and ts is not None and ts <= 1.2 * ti),
                  "cheaper": bool(get(v, "switched", "fuel_spent") < get(v, "invasion", "fuel_spent"))}
    return {
        "P1.7": {"estimate": {"one_head_before_spanning": float(np.mean(before)) if before else None,
                              "one_head_5d_after_spanning": float(np.mean(after)) if after else None,
                              "checkpoints": [len(before), len(after)]},
                 "pass": bool(before and after and np.mean(before) < 0.2 and np.mean(after) > 0.5)},
        "P1.8": {"parts": p18, "pass": all(all(x.values()) for x in p18.values())},
        "P1.9": {"estimate": {v: {r: [get(v, r, "t_percolate_days"), get(v, r, "fuel_spent")] for r in ("invasion", "switched")}
                              for v in ("insulator", "shunt")}, "note": "[days to percolate, fuel spent]",
                 "parts": p19, "pass": all(all(x.values()) for x in p19.values())},
    }


if __name__ == "__main__":
    main()

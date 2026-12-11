"""Bioelectric pattern memory on the model organism: heads, cuts, cancer and energy.

Two organisms share the same minimal bioelectric layer (bioelectric.py) and the
same table-driven bioenergetics (bioenergetic_tissue.py):

* the 48-cell organism (12 x 4), the geometry of the mitochondrial dynamics study;
* the large sheet (32 x 16 = 512 cells), the width of the valence-field sheet.

The long axis is anterior (column 0) to posterior. A developed body carries a
depolarized "head" cap at the anterior end; the rest is polarized trunk. The
pump in every cell is powered by the ATP its mitochondria actually deliver.

Experiments (Levin-lab analogues, each with a control):

1. Two heads and a hidden phenotype: cut out the trunk, block gap junctions for
   the first days of regeneration (octanol), then cut again in plain water;
   plus a dose sweep over block length and strength.
2. Regeneration to the same target: different cut positions and noisy starts.
3. Cancer as disconnection: a patch that loses its junctions and gains a
   depolarizing leak; rescue by forced hyperpolarization or by coupling alone.
4. Energy versus memory: brownouts of different length and depth, then a cut.
5. Cognitive light cone: how far one cell's depolarization spreads.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from statistics import mean

import numpy as np

from .bioelectric import BIO, BioParams, BioelectricTissue, grid_edges
from .bioenergetic_tissue import TissueEnergetics

ESSENTIAL = 0.22  # fuel units per tick, the tissue studies' essential load
OPTIONAL = 0.26
NORMAL_FUEL = 0.60  # per cell per tick: ample
PUMP_SHARE = 0.6  # essential-supply fraction below which the pump starts losing power
WOUND_CURRENT = 40.0  # mV/s depolarizing wound current at a cut face
WOUND_HOURS = 6
DEDIFFERENTIATION = 0.30  # expression lost by blastema cells
OCTANOL_HOURS = 72
REGEN_DAYS = 12
MATURE_DAYS = 10
GENOMIC_BIAS = 0.06  # anterior cells keep slightly less K-channel expression
ONCOGENE_LEAK = 4.0  # leak multiplier in the oncogene patch (depolarizing channel)
PROBE_CURRENT = 60.0  # mV/s into one cell for the light-cone probe
SIGNAL_RANGE = 0.25  # polarity-signal length constant as a fraction of body length
AVERAGE_RANGE = 0.5  # reach of the junctional average, as a fraction of body length


@dataclass(frozen=True)
class Plan:
    name: str
    width: int
    height: int
    head_cols: int
    cut: tuple[int, int]  # trunk fragment columns [a, b)

    @property
    def signal_range(self) -> float:
        """Polarity-signal length constant in cells, a fixed fraction of body length so the gradient scales."""
        return self.width * SIGNAL_RANGE

    def params(self, p: BioParams) -> BioParams:
        return replace(p, d_s=self.signal_range ** 2 / p.tau_s_h, r_range=self.width * AVERAGE_RANGE)


PLANS = {"organism48": Plan("organism48", 12, 4, 2, (3, 9)),
         "sheet512": Plan("sheet512", 32, 16, 4, (8, 24))}


@dataclass
class Body:
    plan: Plan
    tissue: BioelectricTissue
    mito: np.ndarray
    fuel: np.ndarray
    energy: TissueEnergetics
    hours: int = 0

    @property
    def cols(self) -> np.ndarray:
        return np.arange(self.tissue.n) % self.plan.width

    def atp(self) -> np.ndarray:
        """Fraction of full power reaching the Na/K pump.

        The pump is served first within the essential budget (it is roughly a fifth to a
        third of a resting cell's ATP use), so it stays fully powered until the delivered
        essential supply falls below PUMP_SHARE of demand.
        """
        out = self.energy.serve(self.mito, self.fuel, np.zeros(self.tissue.n))
        essential = np.clip(out["essential"] / ESSENTIAL, 0.0, 1.0)
        return np.clip(essential / PUMP_SHARE, 0.0, 1.0)

    def step(self, hours: int = 1, extra: np.ndarray | float = 0.0) -> None:
        for _ in range(hours):
            # One tick is an hour: ion gradients (minutes) fully track the pump within it.
            self.tissue.relax(self.atp(), extra, electrical_s=3600.0)
            self.tissue.consolidate(1.0)
            self.hours += 1

    def copy(self) -> Body:
        return Body(self.plan, self.tissue.copy(), self.mito.copy(), self.fuel.copy(), self.energy, self.hours)


def new_body(plan: Plan, seed: int, p: BioParams | None = None, noise: float = 0.03,
             setup=None) -> Body:
    """Develop a one-headed body: head cap depolarized, trunk polarized, weak genomic polarity.

    ``setup``, if given, is called with the fresh tissue before it matures (to place
    perturbations that should be present during development).
    """
    p = plan.params(BIO if p is None else p)  # read the module setting at call time
    rng = np.random.default_rng(seed)
    n = plan.width * plan.height
    cols = np.arange(n) % plan.width
    bias = GENOMIC_BIAS * (cols / (plan.width - 1) - 0.5) * 2.0 * rng.uniform(0.8, 1.2)
    head = cols < plan.head_cols
    x = np.where(head, p.x_lo, p.x_hi) + rng.normal(0.0, noise, n)
    v = np.where(head, -15.0, -70.0)
    tissue = BioelectricTissue(n, grid_edges(plan.width, plan.height), p, v=v, x=np.clip(x, 0, 1), bias=bias,
                               rng=rng)
    body = Body(plan, tissue, np.ones(n), np.full(n, NORMAL_FUEL), TissueEnergetics(ESSENTIAL, OPTIONAL))
    if setup is not None:
        setup(tissue)
    body.step(24 * MATURE_DAYS)
    return body


def morphology(body: Body) -> dict:
    """Read heads from the voltage pattern: a depolarized end is a head."""
    t, plan = body.tissue, body.plan
    cols = body.cols
    alive_cols = np.unique(cols[t.alive])
    if len(alive_cols) == 0:
        return {"heads": 0, "anterior": False, "posterior": False, "ectopic": 0.0, "label": "dead"}
    lo, hi = alive_cols.min(), alive_cols.max()
    span = max(1, min(plan.head_cols, (hi - lo + 1) // 3))
    depol = t.depolarized

    def end(colset):
        mask = t.alive & np.isin(cols, colset)
        return bool(depol[mask].mean() >= 0.5) if mask.any() else False

    anterior = end(np.arange(lo, lo + span))
    posterior = end(np.arange(hi - span + 1, hi + 1))
    middle = t.alive & (cols >= lo + span) & (cols <= hi - span)
    ectopic = float(depol[middle].mean()) if middle.any() else 0.0
    heads = int(anterior) + int(posterior)
    if ectopic > 0.25:
        label = "disordered"
    elif heads == 1:
        label = "one_head" if anterior else "reversed"
    else:
        label = {0: "headless", 2: "two_heads"}[heads]
    return {"heads": heads, "anterior": anterior, "posterior": posterior, "ectopic": ectopic, "label": label}


def cut(body: Body, keep: tuple[int, int]) -> Body:
    out = body.copy()
    cols = out.cols
    out.tissue.remove(np.nonzero((cols < keep[0]) | (cols >= keep[1]))[0])
    return out


def regenerate(body: Body, *, octanol_hours: int = 0, days: int = REGEN_DAYS, block: float = 1.0) -> Body:
    """Wound both cut faces, optionally block junctions (fraction `block`), and let the fragment settle."""
    t = body.tissue
    cols = body.cols
    alive_cols = np.unique(cols[t.alive])
    lo, hi = alive_cols.min(), alive_cols.max()
    depth = body.plan.head_cols  # blastema depth at each cut face
    anterior_cut, posterior_cut = lo > 0, hi < body.plan.width - 1  # only real cut faces are wounded
    wound = t.alive & (((cols < lo + depth) & anterior_cut) | ((cols > hi - depth) & posterior_cut))
    jitter = t.rng.uniform(0.9, 1.1, t.n)  # cell-to-cell variation in the injury response
    t.x = np.where(wound, np.clip(t.x - DEDIFFERENTIATION * jitter, 0.0, 1.0), t.x)
    open_junctions = t.junction.copy()
    for hour in range(24 * days):
        t.junction = open_junctions * (1.0 - block if hour < octanol_hours else 1.0)
        extra = np.where(wound, WOUND_CURRENT * jitter, 0.0) if hour < WOUND_HOURS else 0.0
        body.step(1, extra)
    t.junction = open_junctions
    return body


def _remap_junctions(t: BioelectricTissue, src: np.ndarray) -> np.ndarray:
    """Per-edge junction settings after regrowth.

    A new edge whose two cells come from an existing edge copies it. One whose cells come
    from the same source cell (a stretched cell and its copy), or from non-neighbours,
    takes the weaker of the two source cells' most open junction: a fully blocked patch
    stays blocked inside, and a cell that was only blocked on one side stays open to its
    own copy.
    """
    lookup = {(int(min(a, b)), int(max(a, b))): j for (a, b), j in zip(t.edges, t.junction)}
    best = np.zeros(t.n)
    np.maximum.at(best, t.edges[:, 0], t.junction)
    np.maximum.at(best, t.edges[:, 1], t.junction)
    out = np.empty(len(t.edges))
    for k, (a, b) in enumerate(t.edges):
        sa, sb = int(src[a]), int(src[b])
        key = (min(sa, sb), max(sa, sb))
        out[k] = lookup[key] if key in lookup else min(best[sa], best[sb])
    return out


def regrow(body: Body, days: int = MATURE_DAYS) -> Body:
    """Restore full length: the fragment's two ends keep their size, its middle stretches (regrowth).

    Keeping the ends at their regenerated width preserves proportion: a head stays a
    head's width instead of being stretched along with the trunk.
    """
    t, plan = body.tissue, body.plan
    cols = body.cols
    alive_cols = np.unique(cols[t.alive])
    lo, hi = alive_cols.min(), alive_cols.max()
    rows = np.arange(t.n) // plan.width
    e = min(plan.head_cols, (hi - lo + 1) // 3)
    full = np.arange(plan.width)
    middle = lo + e + np.rint((full - e) * max(0, (hi - e) - (lo + e)) / max(1, plan.width - 1 - 2 * e))
    source_col = np.where(full < e, lo + full,
                          np.where(full >= plan.width - e, hi - (plan.width - 1 - full), middle)).astype(int)
    src = rows * plan.width + source_col[cols]
    # Every per-cell state and perturbation moves with the cells it belongs to (a patch or
    # clamp lands where its cells land). The genomic bias is positional and stays put.
    for name in ("v", "x", "s", "r", "g_leak_scale", "kir_scale", "x_clamp", "source_scale", "sink_rate"):
        setattr(t, name, getattr(t, name)[src].copy())
    t.junction = _remap_junctions(t, src)
    t.alive = np.ones(t.n, dtype=bool)
    t.c = np.ones(t.n)
    body.step(24 * days)
    return body


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def two_heads(plan: Plan, seeds: range, rounds: int = 3) -> dict:
    """Octanol on a trunk fragment, then repeated cuts in plain water."""
    rows = []
    for seed in seeds:
        base = new_body(plan, seed)
        row = {"seed": seed, "intact": morphology(base)["label"]}
        for arm, octanol in (("water", 0), ("octanol", OCTANOL_HOURS)):
            body = regenerate(cut(base, plan.cut), octanol_hours=octanol)
            history = [morphology(body)["label"]]
            for _ in range(rounds - 1):
                body = regenerate(cut(regrow(body), plan.cut))
                history.append(morphology(body)["label"])
            row[arm] = history
        rows.append(row)
    summary = {}
    for arm in ("water", "octanol"):
        first = [r[arm][0] for r in rows]
        later = [r[arm][1:] for r in rows]
        one_after = [r for r in rows if r[arm][0] == "one_head"]
        summary[arm] = {
            "first_round": {k: first.count(k) for k in sorted(set(first))},
            "two_heads_persist": sum(all(lbl == "two_heads" for lbl in r[arm]) for r in rows),
            "two_heads_first": first.count("two_heads"),
            "cryptic": sum(1 for r in one_after if "two_heads" in r[arm][1:]),
            "one_head_first": len(one_after),
            "later_rounds": {k: sum(h.count(k) for h in later) for k in
                             sorted(set(x for h in later for x in h))},
        }
    return {"plan": plan.name, "animals": len(rows), "summary": summary, "rows": rows}


def octanol_dose(plan: Plan, seeds: range) -> dict:
    """Penetrance against block duration and strength; one water re-cut exposes hidden changes."""
    doses = [(h, 1.0) for h in (0, 6, 9, 12, 24, 72)] + [(72, b) for b in (0.25, 0.5, 0.75)]
    out = []
    bases = [new_body(plan, seed) for seed in seeds]
    for hours, block in doses:
        first, second = [], []
        for base in bases:
            body = regenerate(cut(base, plan.cut), octanol_hours=hours, block=block)
            first.append(morphology(body)["label"])
            second.append(morphology(regenerate(cut(regrow(body), plan.cut)))["label"])
        cryptic = sum(1 for a, b in zip(first, second) if a == "one_head" and b == "two_heads")
        out.append({"hours": hours, "block": block, "two_heads": first.count("two_heads") / len(first),
                    "first": {k: first.count(k) for k in sorted(set(first))},
                    "recut": {k: second.count(k) for k in sorted(set(second))}, "cryptic": cryptic})
    return {"plan": plan.name, "doses": out}


def regeneration_targets(plan: Plan, seeds: range) -> dict:
    """Cut at several positions; check the fragment restores one anterior head."""
    w = plan.width
    cuts = sorted({(plan.head_cols, w // 2 + plan.head_cols), (w // 4, 3 * w // 4), (w // 2 - 1, w - 1),
                   (plan.cut[0], plan.cut[1]), (plan.head_cols + 1, w)})
    variants = {"full": {}, "no_polarity_signal": {"s_drive": 0.0}, "no_consolidation": {"tau_x_h": 1e9}}
    out = {}
    for name, change in variants.items():
        p = replace(BIO, **change)
        counts, per_cut = {}, {str(list(k)): {} for k in cuts}
        for seed in seeds:
            base = new_body(plan, seed, p)
            for keep in cuts:
                lbl = morphology(regenerate(cut(base, keep)))["label"]
                counts[lbl] = counts.get(lbl, 0) + 1
                per_cut[str(list(keep))][lbl] = per_cut[str(list(keep))].get(lbl, 0) + 1
        total = sum(counts.values())
        out[name] = {"counts": counts, "per_cut": per_cut, "one_head_rate": counts.get("one_head", 0) / total,
                     "trials": total}
    return {"plan": plan.name, "cuts": cuts, "variants": out}


def cancer(plan: Plan, seeds: range) -> dict:
    """Patch loses junctions and gains a depolarizing leak; then rescue."""
    out = []
    for seed in seeds:
        base = new_body(plan, seed)
        w, h = plan.width, plan.height
        cols, rows = base.cols, np.arange(base.tissue.n) // w
        size = max(1, h // 4)
        cx, cy = 2 * w // 3, h // 2
        patch = (np.abs(cols - cx) <= size // 2) & (np.abs(rows - cy) <= size // 2)
        touching = patch[base.tissue._a] | patch[base.tissue._b]
        arms = {}
        for arm in ("control", "oncogene_coupled", "oncogene_uncoupled", "uncoupled_hyperpolarized",
                    "oncogene_coupled_large"):
            body = base.copy()
            t = body.tissue
            mask = patch
            if arm == "oncogene_coupled_large":
                big = max(2, h // 2)
                mask = (np.abs(cols - cx) <= big // 2) & (np.abs(rows - cy) <= big // 2)
            if arm != "control":
                t.g_leak_scale = np.where(mask, ONCOGENE_LEAK, 1.0)
            if arm in ("oncogene_uncoupled", "uncoupled_hyperpolarized"):
                t.junction = np.where(touching, 0.0, t.junction)
            if arm == "uncoupled_hyperpolarized":
                t.kir_scale = np.where(mask, 3.0, 1.0)  # forced hyperpolarization (Kir misexpression)
            body.step(24 * 7)
            depol = t.depolarized & mask
            arms[arm] = {"patch_depolarized": float(depol.sum() / mask.sum()),
                         "patch_mean_mV": float(t.v[mask].mean()),
                         "spill_depolarized": float((t.depolarized & ~mask & (body.cols >= plan.head_cols)).sum())}
        out.append(arms)
    summary = {arm: {k: mean(o[arm][k] for o in out) for k in out[0][arm]} for arm in out[0]}
    return {"plan": plan.name, "summary": summary}


def energy_memory(plan: Plan, seeds: range) -> dict:
    """Brownouts starve the pump; does the pattern, and the memory under it, survive?"""
    regimes = {"none": (0, 1.0), "deep_6h": (6, 0.02), "deep_12h": (12, 0.02), "deep_24h": (24, 0.02),
               "deep_72h": (72, 0.02), "mild_72h": (72, 0.25), "half_72h": (72, 0.20)}
    out = {}
    for name, (hours, fuel) in regimes.items():
        intact, after_cut, min_atp = [], [], []
        for seed in seeds:
            body = new_body(plan, seed)
            body.fuel[:] = NORMAL_FUEL * fuel if hours else NORMAL_FUEL
            lowest = 1.0
            for _ in range(hours):
                lowest = min(lowest, float(body.atp().mean()))
                body.step(1)
            body.fuel[:] = NORMAL_FUEL
            body.step(24 * 5)
            intact.append(morphology(body)["label"])
            after_cut.append(morphology(regenerate(cut(body, plan.cut)))["label"])
            min_atp.append(lowest)
        out[name] = {"hours": hours, "fuel_fraction": fuel, "min_pump_atp": mean(min_atp),
                     "intact": {k: intact.count(k) for k in sorted(set(intact))},
                     "after_cut": {k: after_cut.count(k) for k in sorted(set(after_cut))}}
    return {"plan": plan.name, "regimes": out}


def light_cone(plan: Plan, seed: int = 0) -> dict:
    """Depolarize one trunk cell; how far does the change reach at each coupling level?"""
    base = new_body(plan, seed)
    w = plan.width
    centre = (plan.height // 2) * w + (w // 2)
    cols, rows = base.cols, np.arange(base.tissue.n) // w
    dist = np.abs(cols - cols[centre]) + np.abs(rows - rows[centre])
    out = {}
    for scale in (0.0, 0.25, 1.0, 4.0):
        body = base.copy()
        body.tissue.junction = body.tissue.junction * scale
        ref = body.copy()
        ref.tissue.relax(ref.atp(), 0.0, steps=1200)
        extra = np.zeros(body.tissue.n)
        extra[centre] = PROBE_CURRENT
        body.tissue.relax(body.atp(), extra, steps=1200)
        change = np.abs(body.tissue.v - ref.tissue.v)
        reach = int(dist[change > 1.0].max()) if (change > 1.0).any() else 0
        tenth = change > 0.1 * change[centre]
        out[str(scale)] = {"reach_cells": reach, "tenth_reach_cells": int(dist[tenth].max()),
                           "centre_shift_mV": float(change[centre]),
                           "cells_shifted_1mV": int((change > 1.0).sum())}
    return {"plan": plan.name, "coupling_scale": out}


def sensitivity(plan: Plan, seeds: range, drives=(6.0, 8.0, 10.0, 12.0, 14.0, 18.0),
                halves=(1.02, 1.04, 1.06, 1.08, 1.12)) -> dict:
    """Where in (drive, ratio threshold) all four head-decision checks pass."""
    w = plan.width
    front = (plan.head_cols, w // 2 + plan.head_cols)  # anterior fragment
    back = (w // 2 - 1, w - 1)  # posterior fragment
    grid = []
    for drive, half in ((d, h) for d in drives for h in halves):
        p = replace(BIO, s_drive=drive, s_half=half)
        checks = {"water_one_head": 0, "octanol_two_heads": 0, "front_one_head": 0, "back_one_head": 0}
        for seed in seeds:
            base = new_body(plan, seed, p)
            ok = morphology(base)["label"] == "one_head"
            checks["water_one_head"] += ok and morphology(regenerate(cut(base, plan.cut)))["label"] == "one_head"
            checks["octanol_two_heads"] += ok and morphology(
                regenerate(cut(base, plan.cut), octanol_hours=OCTANOL_HOURS))["label"] == "two_heads"
            checks["front_one_head"] += ok and morphology(regenerate(cut(base, front)))["label"] == "one_head"
            checks["back_one_head"] += ok and morphology(regenerate(cut(base, back)))["label"] == "one_head"
        grid.append({"s_drive": drive, "s_half": half, **checks,
                     "all_pass": all(v == len(seeds) for v in checks.values())})
    return {"plan": plan.name, "seeds": len(seeds), "grid": grid}


def study(seeds: int = 12, which: tuple[str, ...] = ("organism48", "sheet512")) -> dict:
    result = {"study": "bioelectric_pattern_memory", "seeds": seeds, "params": BIO.__dict__, "organisms": {}}
    for key in which:
        plan = PLANS[key]
        s = range(seeds)
        result["organisms"][key] = {
            "two_heads": two_heads(plan, s),
            "octanol_dose": octanol_dose(plan, range(min(seeds, 8))),
            "regeneration": regeneration_targets(plan, range(min(seeds, 8))),
            "cancer": cancer(plan, range(min(seeds, 6))),
            "energy_memory": energy_memory(plan, range(min(seeds, 8))),
            "light_cone": light_cone(plan),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--organism", choices=("organism48", "sheet512", "both"), default="both")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--sensitivity", action="store_true", help="scan drive and ratio threshold instead")
    args = parser.parse_args()
    if args.sensitivity:
        res = {key: sensitivity(PLANS[key], range(min(args.seeds, 4)))
               for key in (("organism48", "sheet512") if args.organism == "both" else (args.organism,))}
        if args.format == "json":
            print(json.dumps(res, default=float))
            return
        for key, r in res.items():
            print(f"== {key} sensitivity ({r['seeds']} seeds; pass = all four checks)")
            for g in r["grid"]:
                print(f"  drive {g['s_drive']:5.1f} ratio {g['s_half']:.2f}: water {g['water_one_head']} "
                      f"octanol {g['octanol_two_heads']} front {g['front_one_head']} back {g['back_one_head']}"
                      f"{'  PASS' if g['all_pass'] else ''}")
        return
    which = ("organism48", "sheet512") if args.organism == "both" else (args.organism,)
    result = study(args.seeds, which)
    if args.format == "json":
        print(json.dumps(result, default=float))
        return
    for key, org in result["organisms"].items():
        print(f"== {key}")
        th = org["two_heads"]["summary"]
        print(f"  two heads: water {th['water']}  octanol {th['octanol']}")
        for d in org["octanol_dose"]["doses"]:
            print(f"  octanol {d['hours']:3d} h block {d['block']:.2f}: two-head rate {d['two_heads']:.2f} "
                  f"first {d['first']} recut {d['recut']} cryptic {d['cryptic']}")
        for v, r in org["regeneration"]["variants"].items():
            print(f"  regeneration {v:18s} one-head rate {r['one_head_rate']:.2f} {r['counts']}")
        for arm, r in org["cancer"]["summary"].items():
            print(f"  cancer {arm:26s} {r}")
        for name, r in org["energy_memory"]["regimes"].items():
            print(f"  energy {name:11s} min ATP {r['min_pump_atp']:.2f} intact {r['intact']} after cut {r['after_cut']}")
        print(f"  light cone {org['light_cone']['coupling_scale']}")


if __name__ == "__main__":
    main()

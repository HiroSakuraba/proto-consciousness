"""Run independent sensing, phase-binding and local repair assays at 2,056 cells."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from itertools import product
import json

from . import epistemic_tissue_study as epistemic
from . import local_repair_study as repair
from . import phase_binding_study as binding
from .long_range_study import SIZE


def invoke(function, arguments):
    return function(*arguments)


def run_study(assay: str, seeds: int, start_seed: int, jobs: int, development_seeds: int) -> dict:
    held_out = range(start_seed, start_seed + seeds)
    with ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext() as pool:
        def run(function, cases):
            if pool is None:
                return [function(*args) for args in cases]
            return list(pool.map(partial(invoke, function), cases, chunksize=2))

        if assay == "epistemic":
            separations = (4, 28)
            development = range(development_seeds)
            rows = []
            for separation in separations:
                training = run(epistemic.run_trial, product(development, (separation,), epistemic.CAUSES,
                                                            epistemic.ACTIONS))
                model = epistemic.ActionModel.fit(training)
                cases = (args + (model,) for args in product(held_out, (separation,), epistemic.CAUSES,
                                                             epistemic.POLICIES))
                rows.extend(run(epistemic.run_trial, cases))
            summary = epistemic.summarize(rows)
        elif assay == "binding":
            rows = run(binding.run_trial, product(held_out, binding.ARMS, (0, 1), (12, 32)))
            summary = binding.summarize(rows)
        else:
            rows = run(repair.run_trial, product(held_out, repair.WORLDS, repair.ARMS, (False, True)))
            summary = repair.summarize(rows)
    return {
        "assay": assay, "size": SIZE, "seeds": seeds, "start_seed": start_seed,
        "development_seeds": development_seeds if assay == "epistemic" else None,
        "summary": summary, "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assay", choices=("epistemic", "binding", "repair"))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--start-seed", type=int, default=100)
    parser.add_argument("--development-seeds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.seeds, args.development_seeds, args.jobs) < 1 or args.start_seed < 0:
        parser.error("use positive run counts and a nonnegative starting seed")
    if args.assay == "epistemic" and args.start_seed < args.development_seeds:
        parser.error("held-out seeds must start after the development seeds")
    print(json.dumps(run_study(args.assay, args.seeds, args.start_seed,
                               args.jobs, args.development_seeds), indent=2))


if __name__ == "__main__":
    main()

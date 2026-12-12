"""Held-out lag prediction and causal readout for assembly_lag_study."""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np

from .assembly_lag_study import ARMS, DEVELOPMENT, HELD_OUT, SNAPSHOT_MS, STATE_BIN_MS, SWAPS
from .two_organism_study import COLS, ROWS, T_PROBE

BIN_MS = 5
LAGS_MS = (5, 10, 20, 40, 80, 160, 240)
WINDOWS_MS = {"cue": (225, 450), "quiet_delay": (950, 1350)}
N_ASSEMBLIES = COLS


def load_study(root, seeds):
    data = []
    for seed in seeds:
        with np.load(root / f"seed-{seed}.npz") as archived:
            raw = archived["spikes"][:, :, archived["excitatory"]]
            counts = raw.reshape(len(raw), -1, BIN_MS, raw.shape[-1]).sum(axis=2)
            excitatory = archived["excitatory"]
            columns = archived["columns"][excitatory]
            n_exc = len(columns)
            late = archived["states"][:, SNAPSHOT_MS // STATE_BIN_MS - 1]
            patch_k = late[:, 2 * n_exc:2 * n_exc + COLS * ROWS]
            synaptic = late[:, :n_exc] * late[:, n_exc:2 * n_exc]
            late_features = {
                "synaptic": np.stack([synaptic[:, columns == c].mean(axis=1) for c in range(COLS)], axis=1),
                "potassium": patch_k - patch_k.mean(axis=1, keepdims=True),
            }
            probe = raw[:, int(T_PROBE[0]):]
            rates = np.stack([probe[:, :, columns == c].mean(axis=(1, 2))
                              for c in range(COLS)], axis=1)
            data.append({
                "seed": seed, "counts": counts, "keys": archived["keys"],
                "columns": columns, "late_features": late_features, "probe_calls": rates.argmax(axis=1),
                "swap_keys": archived["swap_keys"], "swap_rows": archived["swap_rows"],
                "training_reps": int(archived["reps"]), "repeats": int(archived["repeats"]),
            })
    return data


def repeat_match(keys):
    """Cyclic reassignment within each delay, cue and distractor setting."""
    lookup = {}
    for i, (arm, rep, cue, distractor) in enumerate(keys):
        lookup.setdefault((arm, cue, distractor), []).append((rep, i))
    result = np.empty(len(keys), dtype=int)
    for entries in lookup.values():
        if len(entries) < 2:
            raise ValueError("A stimulus-matched null needs two or more repeats of each condition")
        indices = [i for _, i in sorted(entries)]
        result[indices] = np.roll(indices, -1)
    return result


def learn_assemblies(development):
    # Pair repeats with the same stimuli and subtract their per-bin responses.
    # A scheduled burst common to both copies cannot create this similarity.
    residuals = []
    for record in development:
        keys, counts = record["keys"], record["counts"]
        others = repeat_match(keys)
        instant = keys[:, 0] == 0
        delta = counts[instant].astype(float) - counts[others[instant]].astype(float)
        lo, hi = np.array(WINDOWS_MS["quiet_delay"]) // BIN_MS
        residuals.append(delta[:, lo:hi].reshape(-1, delta.shape[-1]))
    x = np.vstack(residuals)
    x -= x.mean(axis=0)
    x /= np.maximum(np.linalg.norm(x, axis=0), 1e-12)
    similarity = np.maximum(x.T @ x, 0.0)
    np.fill_diagonal(similarity, 0.0)
    # Normalized spectral clustering on the functional correlation graph.
    degree = np.maximum(similarity.sum(axis=1), 1e-12) ** -0.5
    _, axes = np.linalg.eigh(similarity * np.outer(degree, degree))
    axes = axes[:, -N_ASSEMBLIES:]
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    best = None
    rng = np.random.default_rng(40500)
    for _ in range(16):
        centers = axes[rng.choice(len(axes), N_ASSEMBLIES, replace=False)].copy()
        for _ in range(30):
            d2 = ((axes[:, None] - centers) ** 2).sum(axis=2)
            labels = d2.argmin(axis=1)
            if np.unique(labels).size != N_ASSEMBLIES:
                break
            updated = np.vstack([axes[labels == k].mean(axis=0) for k in range(N_ASSEMBLIES)])
            if np.allclose(updated, centers):
                break
            centers = updated
        if np.unique(labels).size == N_ASSEMBLIES:
            loss = float(((axes - centers[labels]) ** 2).sum())
            if best is None or loss < best[0]:
                best = loss, labels.copy()
    if best is None:
        raise ValueError("Could not infer four nonempty activity assemblies")
    return best[1]


def prepare_assembly_data(records, groups, template=None):
    empirical = []
    for r in records:
        counts = np.stack([r["counts"][:, :, groups == g].mean(axis=-1)
                           for g in range(N_ASSEMBLIES)], axis=-1)
        # Poisson-like transform stabilizes sparse count variance.
        counts = np.sqrt(counts)
        empirical.append((r["keys"], counts))
    if template is None:
        buckets = {}
        for keys, counts in empirical:
            for key, row in zip(keys, counts):
                condition = tuple(key[[0, 2, 3]])
                buckets.setdefault(condition, []).append(row)
        template = {key: np.mean(rows, axis=0) for key, rows in buckets.items()}
    prepared = []
    for (keys, x), r in zip(empirical, records):
        expected = np.asarray([template[tuple(key[[0, 2, 3]])] for key in keys])
        prepared.append((r["seed"], keys, x - expected, repeat_match(keys)))
    return prepared, template


def samples(prepared, arm, window, lag, target):
    first, last = np.array(window) // BIN_MS
    lag_bins = lag // BIN_MS
    times = np.arange(first + 4, last - lag_bins)
    sources = [j for j in range(N_ASSEMBLIES) if j != target]
    for seed, keys, x, permutation in prepared:
        trial = np.flatnonzero(keys[:, 0] == arm)
        if not len(times):
            continue
        local = np.stack([x[trial[:, None], times - k, target] for k in (0, 1, 2, 4)],
                         axis=-1).reshape(-1, 4)
        contemporaries = x[trial[:, None], times][:, :, sources].reshape(-1, len(sources))
        null = x[permutation[trial, None], times][:, :, sources].reshape(-1, len(sources))
        future = x[trial[:, None], times + lag_bins, target].flatten()
        yield seed, local, contemporaries, null, future


def fit(x, y):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-12)
    z = (x - center) / scale
    coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 0.01 * len(z),
                           z.T @ (y - y.mean()))
    return y.mean() - center @ (coef / scale), coef / scale


def features(local, peers, null):
    return [local,
            np.column_stack([local, peers.mean(axis=1)]),
            np.column_stack([local, null.mean(axis=1)]),
            *(np.column_stack([local, peer]) for peer in peers.T)]


def squared_errors(model, x, y):
    intercept, coef = model
    return float(np.sum((y - intercept - x @ coef) ** 2))


def prediction_errors(development, held_out, arm, window, lag):
    scored = {r[0]: [] for r in held_out}
    for target in range(N_ASSEMBLIES):
        train = list(samples(development, arm, window, lag, target))
        if not train:
            return {}
        matrices = [features(local, peers, null) for _, local, peers, null, _ in train]
        design = list(zip(*matrices))
        ys = [t[-1] for t in train]
        # Select the strongest single peer by leaving one development network out.
        peer_scores = []
        for blocks in design[3:]:
            errors = 0.0
            for k in range(len(train)):
                x = np.vstack([v for j, v in enumerate(blocks) if j != k])
                y = np.concatenate([v for j, v in enumerate(ys) if j != k])
                errors += squared_errors(fit(x, y), blocks[k], ys[k])
            peer_scores.append(errors)
        picked = [0, 1, 2, 3 + int(np.argmin(peer_scores))]
        models = [fit(np.vstack(design[j]), np.concatenate(ys)) for j in picked]
        for seed, local, peers, null, future in samples(held_out, arm, window, lag, target):
            designs = features(local, peers, null)
            scored[seed].append([squared_errors(m, designs[j], future)
                                 for j, m in zip(picked, models)])
    # Sum errors across the four target assemblies before taking relative gains.
    return {seed: np.sum(errors, axis=0) for seed, errors in scored.items()}


def bootstrap(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(27)
    draw = rng.choice(values, (10000, len(values)), replace=True).mean(axis=1)
    side = (1 - confidence) / 2
    return {"mean": float(values.mean()), "ci": np.quantile(draw, [side, 1 - side]).tolist(),
            "by_seed": values.tolist()}


def decode_late(development, held_out):
    """Can a fixed decoder identify the cue at the precise pre-swap time?"""
    result = {}
    for name in ("synaptic", "potassium"):
        def select(record):
            instant = record["keys"][:, 0] == 0
            return record["late_features"][name][instant], record["keys"][instant, 2]

        training = [select(r) for r in development]
        x = np.vstack([v for v, _ in training])
        y = np.concatenate([v for _, v in training])
        mu = np.stack([x[y == c].mean(axis=0) for c in range(COLS)])
        sd = np.maximum(x.std(axis=0), 1e-9)
        counts, totals = [], []
        for r in held_out:
            x, y = select(r)
            predicted = (((x[:, None] - mu) / sd) ** 2).sum(axis=2).argmin(axis=1)
            counts.append(int((predicted == y).sum()))
            totals.append(len(y))
        result[name] = {"correct": sum(counts), "trials": sum(totals),
                        "accuracy": bootstrap(np.array(counts) / totals)}
    return result


def score_swaps(records):
    outcomes = {}
    for r in records:
        pairs = {}
        for key, row in zip(r["swap_keys"], r["swap_rows"]):
            trial = tuple(key[:4])
            pairs.setdefault(trial, {})[key[4]] = row
        result = {}
        for arm in (*SWAPS, "native"):
            effects = []
            for columns in pairs.values():
                own, donor, decoded, *rates = columns[arm]
                own, donor = int(own), int(donor)
                base = columns["sham"]
                base_gap = base[3 + donor] - base[3 + own]
                effects.append([rates[donor] - rates[own] - base_gap, decoded == own, decoded == donor,
                                decoded == donor and base[2] != donor])
            result[arm] = np.asarray(effects, dtype=float)
        outcomes[r["seed"]] = result
    out = {}
    for arm in ("native", *SWAPS):
        fits = [r[arm] for r in outcomes.values()]
        out[arm] = {"donor_minus_original_change_hz": bootstrap([f[:, 0].mean() for f in fits]),
                    "original_recall": sum(int(f[:, 1].sum()) for f in fits),
                    "donor_recall": sum(int(f[:, 2].sum()) for f in fits),
                    "new_donor_calls": sum(int(f[:, 3].sum()) for f in fits),
                    "trials": sum(len(f) for f in fits)}
    scores = [{arm: r[arm][:, 0].mean() for arm in SWAPS} for r in outcomes.values()]
    out["contrasts"] = {
        "potassium_given_synaptic_hz": bootstrap([r["both"] - r["synaptic"] for r in scores]),
        "interaction_hz": bootstrap([r["both"] - r["synaptic"] - r["potassium"] for r in scores]),
    }
    return out


def analyze(root, development_seeds=DEVELOPMENT, held_out_seeds=HELD_OUT):
    dev_ids, eval_ids = set(development_seeds), set(held_out_seeds)
    if (min(len(dev_ids), len(eval_ids)) < 2 or dev_ids & eval_ids
            or len(dev_ids) != len(development_seeds) or len(eval_ids) != len(held_out_seeds)):
        raise ValueError("Use disjoint development and evaluation cohorts of distinct networks")
    development, held_out = (load_study(root, seeds) for seeds in (development_seeds, held_out_seeds))
    groups = learn_assemblies(development)
    train_rows, template = prepare_assembly_data(development, groups)
    held_out_rows, _ = prepare_assembly_data(held_out, groups, template)
    results = {"development": list(development_seeds), "held_out": list(held_out_seeds),
               "assembly_sizes": np.bincount(groups).tolist(),
               "assembly_assignment": groups.tolist(),
               "assembly_by_column": [[int(np.sum((groups == g) & (development[0]["columns"] == c)))
                                       for c in range(N_ASSEMBLIES)] for g in range(N_ASSEMBLIES)],
               "training_reps": held_out[0]["training_reps"], "repeats": held_out[0]["repeats"],
               "pre_swap_decoding": decode_late(development, held_out),
               "delay_recall": {},
               "swaps": score_swaps(held_out), "lags": {}, "paired_delay": {}}
    for arm_idx, arm in enumerate(ARMS):
        per_seed = []
        for r in held_out:
            select = r["keys"][:, 0] == arm_idx
            n_correct = int(np.sum(r["probe_calls"][select] == r["keys"][select, 2]))
            per_seed.append((n_correct, int(select.sum())))
        correct, total = np.array(per_seed).T
        results["delay_recall"][arm] = {"correct": int(correct.sum()), "trials": int(total.sum()),
                                       "accuracy": bootstrap(correct / total)}
    if results["delay_recall"]["instant"]["correct"] != results["swaps"]["native"]["original_recall"]:
        raise ValueError("Archived instant-arm spikes and native probe scores disagree")
    for window_name, window in WINDOWS_MS.items():
        available = [lag for lag in LAGS_MS if window[1] - window[0] > lag + 4 * BIN_MS]
        results["lags"][window_name] = per_arm = {}
        for arm_idx, arm in enumerate(ARMS):
            per_arm[arm] = {}
            for lag in available:
                errors = prediction_errors(train_rows, held_out_rows, arm_idx, window, lag)
                rows = np.array([errors[r["seed"]] for r in held_out])
                base, live, null, single = rows.T
                scale = 100 / np.maximum(base, 1e-15)
                corrected = (null - live) * scale
                per_arm[arm][lag] = {"extra_vs_local_pct": bootstrap((base - live) * scale),
                                     "extra_vs_matched_repeat_pct": bootstrap(corrected),
                                     "extra_vs_single_peer_pct": bootstrap((single - live) * scale),
                                     "above_null_family_ci": bootstrap(corrected, 1 - 0.05 / len(available))["ci"]}
        results["paired_delay"][window_name] = {}
        for lag in available:
            fixed = np.array(per_arm["fixed"][lag]["extra_vs_matched_repeat_pct"]["by_seed"])
            spread = np.array(per_arm["spread"][lag]["extra_vs_matched_repeat_pct"]["by_seed"])
            results["paired_delay"][window_name][lag] = bootstrap(spread - fixed)
    return results


def analyze_swaps(root, development_seeds=DEVELOPMENT, held_out_seeds=HELD_OUT):
    """The state-swap part alone, for runs made with ``--arms instant`` (no delay arms)."""
    development, held_out = (load_study(root, seeds) for seeds in (development_seeds, held_out_seeds))
    correct = [int(np.sum(r["probe_calls"][r["keys"][:, 0] == 0] == r["keys"][r["keys"][:, 0] == 0, 2]))
               for r in held_out]
    total = [int(np.sum(r["keys"][:, 0] == 0)) for r in held_out]
    out = {"development": list(development_seeds), "held_out": list(held_out_seeds),
           "pre_swap_decoding": decode_late(development, held_out), "swaps": score_swaps(held_out),
           "instant_recall": {"correct": sum(correct), "trials": sum(total),
                              "accuracy": bootstrap(np.array(correct) / np.array(total))}}
    if out["instant_recall"]["correct"] != out["swaps"]["native"]["original_recall"]:
        raise ValueError("Archived instant-arm spikes and native probe scores disagree")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--development", type=int, nargs="+", default=DEVELOPMENT)
    parser.add_argument("--held-out", type=int, nargs="+", default=HELD_OUT)
    parser.add_argument("--swaps-only", action="store_true", help="for traces collected with --arms instant")
    args = parser.parse_args()
    result = (analyze_swaps if args.swaps_only else analyze)(args.traces, args.development, args.held_out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

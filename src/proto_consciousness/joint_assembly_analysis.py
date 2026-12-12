"""Score future assembly combinations on held-out tissue, and audit timing replay."""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np

from .assembly_lag_analysis import (BIN_MS, LAGS_MS, N_ASSEMBLIES, WINDOWS_MS, bootstrap,
                                    learn_assemblies, load_study, repeat_match)
from .assembly_timing_study import CONDITIONS, START_MS, STOP_MS
from .assembly_lag_study import DEVELOPMENT, HELD_OUT

PATTERN_COUNT = 1 << N_ASSEMBLIES
PATTERN_BITS = 1 << np.arange(N_ASSEMBLIES)
ACTIVE_COUNT = np.array([k.bit_count() for k in range(PATTERN_COUNT)])
HISTORY = (0, 1, 2, 4)
RIDGE = 0.03


def load_networks(path, seeds):
    out = []
    for seed in seeds:
        with np.load(path / f"seed-{seed}.npz") as trace:
            exc = trace["excitatory"]
            spikes = trace["spikes"][:, :, exc]
            counts = spikes.reshape(len(spikes), -1, BIN_MS, spikes.shape[-1]).sum(axis=2)
            record = {"seed": seed, "keys": trace["keys"], "counts": counts,
                      "columns": trace["columns"][exc], "exc": exc,
                      "neuron_columns": trace["columns"], "intervention": trace["intervention"],
                      "input_error": float(trace["max_input_error"])}
            if tuple(trace["conditions"]) != CONDITIONS:
                raise ValueError("Unexpected intervention axis")
            if record["intervention"].size:
                live = trace["spikes"][:, START_MS:]
                arms = record["intervention"]
                if arms.shape != (len(live), len(CONDITIONS), *live.shape[1:]):
                    raise ValueError(f"Incomplete timing trials for seed {seed}")
                if not (np.array_equal(live, arms[:, 0]) and np.array_equal(live, arms[:, 1])):
                    raise ValueError(f"Live and unshifted replay spikes differ on seed {seed}")
            out.append(record)
    return out


def activity(records, groups, template=None, thresholds=None):
    counts = [np.stack([r["counts"][:, :, groups == j].mean(axis=-1)
                        for j in range(N_ASSEMBLIES)], axis=-1) for r in records]
    if template is None:
        buckets = {}
        for r, count in zip(records, counts):
            for key, row in zip(r["keys"], count):
                buckets.setdefault(tuple(key[2:]), []).append(row)
        template = {key: np.mean(rows, axis=0) for key, rows in buckets.items()}
    if thresholds is None:
        start, end = np.asarray(WINDOWS_MS["quiet_delay"]) // BIN_MS
        thresholds = np.median(np.concatenate([count[:, start:end].reshape(-1, N_ASSEMBLIES)
                                               for count in counts]), axis=0)
    networks = []
    for r, count in zip(records, counts):
        expected = np.stack([template[tuple(key[2:])] for key in r["keys"]])
        patterns = (count > thresholds) @ PATTERN_BITS
        networks.append((np.sqrt(count) - np.sqrt(expected), np.sqrt(expected), patterns,
                         repeat_match(r["keys"])))
    return networks, template, thresholds


def design(network, window, lag):
    residual, expected, patterns, matched = network
    lo, hi = np.array(window) // BIN_MS
    lead = lag // BIN_MS
    t = np.arange(lo + max(HISTORY), hi - lead)
    actual = np.stack([residual[:, t - offset] for offset in HISTORY], axis=-2)
    null = actual[matched]
    y = patterns[:, t + lead].ravel()
    context = expected[:, t + lead].reshape(-1, N_ASSEMBLIES)
    pool = actual.mean(axis=-1).reshape(-1, len(HISTORY))
    pair = np.concatenate((context, pool), axis=1)
    # Retain the same overall firing history when passing group identity to either model.
    contrasts = actual - actual.mean(axis=-1, keepdims=True)
    joint = contrasts.reshape(len(y), -1)
    repeats = null - null.mean(axis=-1, keepdims=True)
    matrices = [context, pair, np.column_stack((pair, joint)),
                np.column_stack((pair, repeats.reshape(len(y), -1)))]
    matrices.extend(np.column_stack((pair, contrasts[:, :, :, j].reshape(len(y), -1)))
                    for j in range(N_ASSEMBLIES))
    return matrices, y


def softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    relative = np.exp(shifted)
    return relative / relative.sum(axis=-1, keepdims=True)


def fit_patterns(features, y):
    """Regularized multinomial classifier using a fixed convex optimization schedule."""
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-9)
    z = np.column_stack((np.ones(len(y)), (features - center) / scale))
    labels = np.eye(PATTERN_COUNT)[y]
    # Start from smoothed class frequencies. The intercept has a weak prior to avoid an
    # ill-conditioned optimizer when a rare pattern never occurred in development.
    weights = np.zeros((z.shape[1], PATTERN_COUNT))
    weights[0] = np.log((labels.sum(axis=0) + 0.5) / (len(y) + PATTERN_COUNT / 2))
    weights[0] -= weights[0].mean()
    reg = np.full((z.shape[1], 1), RIDGE)
    reg[0] = 0.0001
    pace = 1.0 / (0.5 * np.linalg.eigvalsh(z.T @ z / len(z))[-1] + RIDGE)
    current = weights.copy()
    for i in range(170):
        gradient = z.T @ (softmax(z @ current) - labels) / len(z) + reg * current
        candidate = current - pace * gradient
        current = candidate + i / (i + 3) * (candidate - weights)
        weights = candidate
    return center, scale, weights


def pattern_logits(model, features):
    center, scale, weights = model
    return weights[0] + ((features - center) / scale) @ weights[1:]


def logit_loss(logits, y):
    chosen = logits[np.arange(len(y)), y]
    matching = ACTIVE_COUNT[None, :] == ACTIVE_COUNT[y, None]
    # Joint log loss = count log loss + composition loss at the observed count.
    maximum = np.logaddexp.reduce(logits, axis=1)
    count_mass = np.logaddexp.reduce(np.where(matching, logits, -np.inf), axis=1)
    return np.array([np.mean(maximum - chosen), np.mean(count_mass - chosen),
                     np.mean(maximum - count_mass)]) / np.log(2.0)


def pattern_loss(model, features, y):
    return logit_loss(pattern_logits(model, features), y)


def fit_blocks(matrices, ys, feature, omit=None):
    x = np.concatenate([row[feature] for i, row in enumerate(matrices) if i != omit])
    y = np.concatenate([y for i, y in enumerate(ys) if i != omit])
    return fit_patterns(x, y)


def predictive_test(dev, held_out, window, lag):
    matrices, ys = zip(*(design(r, window, lag) for r in dev))
    contenders = range(1, 4 + N_ASSEMBLIES)
    validation = {k: [pattern_logits(fit_blocks(matrices, ys, k, omit=i), row[k])
                      for i, row in enumerate(matrices)] for k in contenders}
    strongest = min(range(4, 4 + N_ASSEMBLIES), key=lambda k: np.mean([
        logit_loss(value, y)[1] for value, y in zip(validation[k], ys)
    ]))
    pool = validation[1]
    weights = (0, 0.125, 0.25, 0.5, 1.0)
    shrinkage = {k: min(weights, key=lambda w: np.mean([
        logit_loss(base + w * (value - base), y)[1]
        for base, value, y in zip(pool, validation[k], ys)
    ])) for k in (2, 3, strongest)}
    indices = [0, 1, 2, 3, strongest]
    models = [fit_blocks(matrices, ys, k) for k in indices]
    losses, shrunken = [], []
    for r in held_out:
        features, y = design(r, window, lag)
        logits = [pattern_logits(m, features[k]) for m, k in zip(models, indices)]
        losses.append([logit_loss(value, y) for value in logits])
        base = logits[1]
        shrunken.append([logit_loss(base + shrinkage.get(k, 1) * (value - base), y)
                         for k, value in zip(indices, logits)])
    return np.asarray(losses), strongest - 4, np.asarray(shrunken), [
        shrinkage[k] for k in (2, 3, strongest)
    ]

def paired(values, confidence=0.95):
    return bootstrap(np.asarray(values, dtype=float), confidence)


def timing_metrics(record):
    if not record["intervention"].size:
        raise ValueError(f"Timing trials were not recorded for seed {record['seed']}")
    scores, labels = [], record["keys"][:, 2:]
    for (cue, distractor), traces in zip(labels, record["intervention"]):
        per_arm = []
        for trace in traces:
            quiet_spikes = trace[:STOP_MS - START_MS]
            quiet = quiet_spikes.mean(axis=0) * 1000
            probe = trace[STOP_MS - START_MS:]
            columns = record["neuron_columns"]
            exc = record["exc"]
            rates = np.array([probe[:, (columns == j) & exc].mean() * 1000
                              for j in range(N_ASSEMBLIES)])
            neutral = [j for j in range(N_ASSEMBLIES) if j not in (cue, distractor)]
            series = np.stack([quiet_spikes[:, (columns == j) & exc].sum(axis=1)
                               .reshape(-1, BIN_MS).sum(axis=1) for j in range(N_ASSEMBLIES)])
            centered = series - series.mean(axis=1, keepdims=True)
            normalized = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
            correlation = (normalized @ normalized.T)[np.triu_indices(N_ASSEMBLIES, k=1)].mean()
            per_arm.append([float(rates.argmax() == cue), rates[cue] - rates[neutral].mean(),
                            rates[distractor] - rates[neutral].mean(), quiet[exc].mean(),
                            quiet[~exc].mean(), probe[:, exc].mean() * 1000,
                            *(quiet[(columns == j) & exc].mean() for j in range(N_ASSEMBLIES)), correlation])
        scores.append(per_arm)
    return np.asarray(scores)


def summarize_timing(held_out):
    data = np.stack([timing_metrics(r) for r in held_out])
    means = data.mean(axis=1)
    names = ("recall", "cue_contrast_hz", "distractor_contrast_hz", "quiet_exc_hz",
             "quiet_inh_hz", "probe_exc_hz", *(f"quiet_column_{j}_hz" for j in range(N_ASSEMBLIES)),
             "quiet_column_correlation")
    outcomes = {name: {
        "correct": int(data[:, :, i, 0].sum()), "trials": int(np.prod(data.shape[:2])),
        "means": {metric: paired(means[:, i, j]) for j, metric in enumerate(names)},
    } for i, name in enumerate(CONDITIONS)}
    for i, arm in enumerate(CONDITIONS):
        differences = [r["intervention"][:, i] != r["intervention"][:, 1] for r in held_out]
        compared = STOP_MS - START_MS
        outcomes[arm]["changed_quiet_spike_trials"] = sum(
            int(np.any(mask[:, :compared], axis=(1, 2)).sum()) for mask in differences)
        outcomes[arm]["changed_probe_spike_trials"] = sum(
            int(np.any(mask[:, compared:], axis=(1, 2)).sum()) for mask in differences)
    if not np.array_equal(data[:, :, 0], data[:, :, 1]):
        raise ValueError("The unshifted replay did not match live")
    contrasts = {}
    for name, comparison in (("relative_minus_replay", (3, 1)), ("common_minus_replay", (2, 1)),
                             ("relative_minus_common", (3, 2))):
        a, b = comparison
        scores = {metric: paired(means[:, a, i] - means[:, b, i]) for i, metric in enumerate(names)}
        # Relative rate margins are diagnostic equivalence checks, not a post-selection rule.
        for i, field in enumerate(names[3:-1], start=3):
            base = means[:, b, i]
            ratio = 100 * (means[:, a, i] - base) / np.maximum(base, 1e-12)
            scores[field + "_pct"] = paired(ratio)
        contrasts[name] = scores
    return {"arms": outcomes, "paired": contrasts,
            "max_input_error": max(r["input_error"] for r in held_out)}


def analyze_prediction(calibration, held_out):
    groups = learn_assemblies(calibration)
    dev, template, thresholds = activity(calibration, groups)
    actual, _, _ = activity(held_out, groups, template, thresholds)
    result = {"development": list(DEVELOPMENT), "held_out": list(HELD_OUT),
              "thresholds": thresholds.tolist(), "assignment": groups.tolist(),
              "assembly_by_column": [[int(np.sum((groups == g) & (calibration[0]["columns"] == c)))
                                      for c in range(N_ASSEMBLIES)] for g in range(N_ASSEMBLIES)],
              "prediction": {}, "active_group_counts": {}}
    for phase, window in WINDOWS_MS.items():
        lo, hi = np.array(window) // BIN_MS
        counts = np.concatenate([ACTIVE_COUNT[row[2][:, lo:hi]].ravel() for row in actual])
        result["active_group_counts"][phase] = np.bincount(counts, minlength=N_ASSEMBLIES + 1).tolist()
        summary = result["prediction"][phase] = {}
        lags = [ms for ms in LAGS_MS if window[1] - window[0] > max(HISTORY) * BIN_MS + ms]
        for lag in lags:
            loss, chosen, shrunken, weights = predictive_test(dev, actual, window, lag)
            measures = {}
            for name, baseline in (("context", 0), ("pool", 1), ("matched_repeat", 3), ("single", 4)):
                improvement = loss[:, baseline] - loss[:, 2]
                measures[name] = {target: paired(improvement[:, i])
                                  for i, target in enumerate(("joint", "composition", "count"))}
                if name != "context":
                    measures[name]["composition_family_ci"] = paired(
                        improvement[:, 1], 1 - 0.05 / (3 * len(lags)))["ci"]
            summary[lag] = {"single_assembly": chosen, "improvement_bits": measures,
                            "shrinkage_sensitivity": {
                                "deviation_weights": dict(zip(("joint", "matched_repeat", "single"), weights)),
                                "composition_bits": {name: paired(shrunken[:, k, 1] - shrunken[:, 2, 1])
                                                     for name, k in (("pool", 1), ("matched_repeat", 3), ("single", 4))}
                            }}
    return result


def analyze(root):
    calibration = load_networks(root, DEVELOPMENT)
    held_out = load_networks(root, HELD_OUT)
    result = analyze_prediction(calibration, held_out)
    result["timing"] = summarize_timing(held_out)
    return result


def archived_prediction(root):
    def instant_only(seeds):
        records = load_study(root, seeds)
        for r in records:
            select = r["keys"][:, 0] == 0
            r["keys"] = r["keys"][select]
            r["counts"] = r["counts"][select]
        return records

    return analyze_prediction(instant_only(DEVELOPMENT), instant_only(HELD_OUT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archived-prediction", action="store_true",
                        help="only score the instant traces archived by the earlier lag study")
    args = parser.parse_args()
    result = archived_prediction(args.traces) if args.archived_prediction else analyze(args.traces)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

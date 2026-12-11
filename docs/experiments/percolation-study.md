# Experiment 1: percolation, or when damaged cells cut the body's communication network

`src/proto_consciousness/percolation_study.py` turns Nayak, Drozdowski, … Hannezo & Hirashima, *Epithelial network percolation reshapes collective mechanochemical dynamics and modes of competitive cell elimination* (bioRxiv 10.64898/2026.11.17.767171, a preprint), into an experiment on the organism. It follows section 2 of the design document (`three-experiment-designs.html`). Phase A results are in `percolation-study-phase-a.json.gz`, phase B results in `percolation-study-phase-b.json.gz`, and the scored predictions in `percolation-study-predictions.json`.

## The idea

In the preprint, DNA-damaged cells scattered among healthy epithelial cells act as insulators, and the tissue-wide ERK waves vanish. As the healthy cells eliminate the damaged ones, the healthy network crosses a percolation threshold, and the waves return. The way they eliminate also switches: one-on-one invasion with protrusions before the threshold, collective squeezing after.

In our organism, long-range coordination runs through the polarity signal, which moves only through open gap junctions and tells each cut fragment where its head should be. The question is whether scattering "mute" cells through the body collapses that coordination at a sharp threshold, whether the threshold is ordinary site percolation, and whether clearing the mute cells brings it back.

## The model

**Mute cells.** They are alive, never become head (expression clamped high), and make no polarity signal. Two kinds:

- **Insulator:** every junction touching the cell is blocked.
- **Shunt:** junctions stay open, but the cell is unresponsive (leak ×4) and destroys the polarity signal at the head rate.

**Holes** (removed cells) are the inert control. Two new per-cell fields on `BioelectricTissue` support this: `source_scale` and `sink_rate`, both defaulting to the old behaviour. `bioelectric_study.new_body` also gains a `setup` hook, so perturbations can be placed before the body matures. With these left at their defaults, existing results are unchanged.

**Phase A, a static sweep.** Healthy occupancy φ (the fraction of non-head cells that are healthy) runs from 1.00 down to 0.40 in 12 steps. The head cap is always healthy. Mute cells are placed uniformly at random, or clustered (the lowest values of a smoothed random field). Each animal develops for 10 days with its mute cells in place. Then five readouts:

| # | Readout | Definition | Counts as working if |
|---|---|---|---|
| R1 | Spanning | A path of healthy–healthy edges from the head column to the tail column | — |
| R2 | Gradient fidelity | Spearman ρ between the polarity signal and column, over healthy trunk cells | ρ ≥ 0.8 |
| R3 | Direction reading | Fraction of healthy cells in the front and back thirds whose signal/average ratio is on the right side of 1 | ≥ 0.8 |
| R4 | Voltage reach | Cells shifted more than 1 mV by a 60 mV/s probe into the healthy cell nearest the centre | — |
| R5 | Regeneration | Morphology after the standard cut, ignoring mute cells (they cannot be heads) | one head |

The "working" cut-offs were fixed when the code was written, before the sweep ran. Thresholds are maximum-likelihood logistic fits of "working" against φ, with a bootstrap over animals within each φ (400 resamples).

- **`sheet512`** (32 × 16): all arms — random insulators, shunts and holes, plus clustered insulators and shunts. 20 animals per φ.
- **`sheet2048`** (64 × 32, head 8 columns, cut 16–47): random insulators and shunts only, to check whether the threshold sharpens with size. 10 animals per φ.

**Phase B, competition.** Start from a developed `sheet512` body at φ = 0.50 (random insulators, then shunts) and run 30 days with one of four rules:

| Rule | Event rate per mute cell per hour | Fuel cost to attackers |
|---|---|---|
| Invasion | 0.01 × (healthy neighbours / 4) | 0.6 × ESSENTIAL, paid by one attacker |
| Squeezing | 0.04 if at least 3 healthy neighbours | 0.15 × ESSENTIAL, shared |
| Switched | Invasion until the healthy network spans, then squeezing | as above |
| Mixed | both, always | as above |

- **Pump-power gate (the "ERK" gate).** Attackers need pump power of at least 0.95.
- **Replacement.** An eliminated mute cell becomes a copy of its attacker, and its junctions to healthy neighbours reopen.
- **Checkpoints.** The standard cut is done on copies of the body at days 0, 5, 10, 20 and 30.
- **Seeds.** 12 per rule and kind of mute cell.
- **Sensitivity runs.** The invasion and squeezing rates were each scaled ×0.5 and ×2 for the invasion and switched rules, on insulators.

## Phase A results

**Thresholds.** Each cell is a fitted midpoint φ with its 95% bootstrap interval. Function is lost *above* the φ shown.

| Arm | Spanning | Gradient fidelity | Direction reading | One-head regeneration |
|---|---|---|---|---|
| 512, random insulators | 0.625 [0.615, 0.640] | 0.630 [0.610, 0.645] | 0.720 [0.705, 0.730] | 0.680 [0.665, 0.695] |
| 512, random holes | 0.625 [0.615, 0.640] | 0.630 [0.610, 0.645] | 0.720 [0.705, 0.730] | 0.680 [0.665, 0.695] |
| 512, random shunts | 0.625 [0.615, 0.640] | 0.855 [0.825, 0.890] | 0.765 [0.725, 0.810] | 0.905 [0.885, 0.930] |
| 512, clustered insulators | 0.615 [0.590, 0.645] | 0.455 [0.385, 0.505] | 0.590 [0.550, 0.620] | 0.535 [0.480, 0.580] |
| 512, clustered shunts | 0.615 [0.590, 0.645] | 0.955 [0.890, 1.000] | 0.815 [0.750, 0.875] | 0.635 [0.570, 0.700] |
| 2048, random insulators | 0.625 [0.610, 0.640] | 0.615 [0.605, 0.630] | 0.720 [0.700, 0.740] | 0.695 [0.675, 0.705] |
| 2048, random shunts | 0.625 [0.610, 0.640] | 0.845 [0.810, 0.895] | 0.725 [0.685, 0.765] | 0.910 [0.900, 0.950] |

**Curves** (`sheet512`, random placement; 20 animals per φ, or 10 on `sheet2048`):

| φ | Spans | Largest healthy cluster | Fidelity | Direction | Voltage reach (cells) | One head | Two heads | Shunts: one head | 2048: spans | 2048: one head |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 5.0 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| 0.90 | 1.00 | 1.00 | 1.00 | 0.92 | 4.5 | 1.00 | 0.00 | 0.20 | 1.00 | 1.00 |
| 0.80 | 1.00 | 1.00 | 0.98 | 0.87 | 3.6 | 1.00 | 0.00 | 0.15 | 1.00 | 1.00 |
| 0.75 | 1.00 | 0.99 | 0.94 | 0.83 | 4.0 | 0.95 | 0.05 | 0.10 | 1.00 | 1.00 |
| 0.70 | 1.00 | 0.97 | 0.88 | 0.78 | 3.7 | 0.60 | 0.40 | 0.05 | 0.90 | 0.60 |
| 0.66 | 0.80 | 0.85 | 0.84 | 0.73 | 3.4 | 0.45 | 0.55 | 0.05 | 0.90 | 0.10 |
| 0.62 | 0.50 | 0.73 | 0.79 | 0.74 | 3.2 | 0.00 | 1.00 | 0.00 | 0.60 | 0.00 |
| 0.59 | 0.10 | 0.54 | 0.70 | 0.68 | 3.2 | 0.10 | 0.90 | 0.00 | 0.10 | 0.00 |
| 0.56 | 0.05 | 0.48 | 0.68 | 0.68 | 3.4 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| 0.52 | 0.00 | 0.39 | 0.60 | 0.64 | 2.6 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| 0.48 | 0.00 | 0.33 | 0.52 | 0.64 | 2.9 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| 0.40 | 0.00 | 0.32 | 0.43 | 0.61 | 2.4 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |

### Predictions, phase A

| # | Prediction | Observed | Verdict |
|---|---|---|---|
| P1.1 | Spanning midpoint overlaps 0.55–0.65 (site percolation 0.593), and the curve is steeper on `sheet2048` | Midpoint 0.625 [0.615, 0.640] on both sizes. The fitted widths are equal, because both transitions fall inside one step of the φ grid (0.66 → 0.59), so a difference in steepness can't be resolved. | **Fail** (steepness unresolved) |
| P1.2 | Gradient, direction and regeneration collapse at or above the spanning midpoint | Regeneration 0.680, direction 0.720, gradient 0.630, against spanning 0.625 | **Pass** |
| P1.3 | Below threshold, regeneration fails toward two heads, not none | At φ ≤ 0.52 every fragment regenerated two heads (60/60 on `sheet512`); none were headless | **Pass** |
| P1.4 | Shunts do more damage than insulators (higher midpoints) | Regeneration 0.905 against 0.680; gradient 0.855 against 0.630 | **Pass** |
| P1.5 | Clustered placement keeps spanning down to lower φ | 0.615 against 0.625. The intervals overlap, so the difference isn't significant. | **Pass** (marginal) |
| P1.6 | Voltage reach changes little with φ | Falls to 52% of intact by φ = 0.52 | **Fail** |
| control | Holes behave exactly like insulators | Identical on every readout and seed | **Pass** |

## Phase B results

Start at φ = 0.50, 12 animals per row:

| Mute cells | Rule | Percolated | Days to span | Fuel spent | Invasions / squeezes | φ at day 30 | One head: day 0 / 5 / 10 / 30 |
|---|---|---|---:|---:|---|---:|---|
| insulator | invasion | 12/12 | 1.80 | 29.4 | 223 / 0 | 1.00 | 0.00 / 1.00 / 1.00 / 1.00 |
| insulator | squeezing | 12/12 | 1.22 | 3.6 | 0 / 108 | 0.74 | 0.00 / 0.83 / 0.67 / 0.67 |
| insulator | switched | 12/12 | 1.80 | 9.3 | 45 / 102 | 0.83 | 0.00 / 1.00 / 1.00 / 1.00 |
| insulator | mixed | 12/12 | 0.53 | 15.6 | 83 / 141 | 1.00 | 0.00 / 1.00 / 1.00 / 1.00 |
| shunt | invasion | 12/12 | 1.80 | 29.4 | 223 / 0 | 1.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| shunt | squeezing | 12/12 | 1.22 | 3.6 | 0 / 108 | 0.74 | 0.00 / 0.00 / 0.00 / 0.00 |
| shunt | switched | 12/12 | 1.80 | 9.3 | 45 / 102 | 0.83 | 0.00 / 0.00 / 0.00 / 0.00 |
| shunt | mixed | 12/12 | 0.53 | 15.6 | 83 / 141 | 1.00 | 0.00 / 0.00 / 0.00 / 0.08 |

**Sensitivity** (insulators; rates scaled from the defaults λ_inv = 0.01, λ_sq = 0.04):

| Rates (invasion × / squeezing ×) | Rule | Days to span | Fuel | φ at day 30 | One head at day 30 |
|---|---|---:|---:|---:|---:|
| 0.5 / 1.0 | invasion | 3.63 | 26.9 | 0.95 | 1.00 |
| 0.5 / 1.0 | switched | 3.63 | 9.4 | 0.83 | 0.92 |
| 2.0 / 1.0 | invasion | 0.98 | 29.6 | 1.00 | 1.00 |
| 2.0 / 1.0 | switched | 0.98 | 9.9 | 0.84 | 1.00 |
| 1.0 / 0.5 | invasion | 1.80 | 29.4 | 1.00 | 1.00 |
| 1.0 / 0.5 | switched | 1.80 | 9.3 | 0.83 | 1.00 |
| 1.0 / 2.0 | invasion | 1.80 | 29.4 | 1.00 | 1.00 |
| 1.0 / 2.0 | switched | 1.80 | 9.3 | 0.83 | 1.00 |

### Predictions, phase B

| # | Prediction | Observed | Verdict |
|---|---|---|---|
| P1.7 | Recovery tracks the time the healthy network first spans: off before it, on within a few days after | Before spanning: 0/96 checkpoints one-headed. Five or more days after: 92% for insulators (133/144), but only 1% for shunts (2/144). Pooled: 47%. | **Fail** as scored (passes for insulators) |
| P1.8 | Squeezing alone stalls before percolation; invasion alone costs the most fuel | Squeezing reaches spanning in 1.22 days, faster than invasion (1.80), and stalls only afterwards, at φ = 0.74. The mixed rule is fastest (0.53). Invasion costs the most (29.4). | **Fail** (the stall part) |
| P1.9 | Topology-switched is as fast as invasion and cheaper | Same days to span (1.80); fuel 9.3 against 29.4 | **Pass** |

## Corrections (Codex review of PR #33)

Two bugs were fixed and every affected number above was regenerated:

- **Gradient fidelity now gives tied columns their average rank.** Every column holds many cells, and the old double-argsort ranking broke those ties arbitrarily, which pulled fidelity down. All 1,200 phase A animals were rebuilt from their seeds and re-measured (spanning and direction reproduced exactly; hole animals are identical to insulator animals by construction). Low-φ fidelity rose noticeably (0.44 → 0.60 at φ = 0.52), but the fitted fidelity midpoint moved only from 0.635 to 0.630, so P1.2 and P1.4 still pass.
- **Invasion now copies the attacker that paid for it.** The fuel was charged to a randomly chosen attacker but the state of the first attacker in the list was copied. Phase B was rerun: invasion and switched rules are unchanged; squeezing now takes 1.22 days to span (was 0.96) and the mixed rule 0.53 (was 0.67). No verdict changed.

## What this shows

- **The body's pattern memory has a sharp connectivity threshold, and it sits above plain percolation.**
  - Regeneration fails when 32% of trunk cells are mute (φ = 0.68), while the healthy network still spans until φ ≈ 0.62.
  - Below the threshold, the failure is always *two heads*. Each wound is cut off from the gradient that would tell it it's a tail, the same mechanism as the octanol junction block in `bioelectric-pattern-memory.md`. Scattered damage acts like a junction-blocking drug.
- **Silent damage and active damage are different.**
  - Insulators only cut paths; they behave exactly like holes. Remove them and the body plan returns.
  - Shunts stay connected and drain their neighbours. At high doses they depolarize healthy cells, whose expression then locks that state in, so the body plan is *erased*. Clearing every shunt later doesn't bring it back: at day 30, 0 of 12 animals under invasion and 1 of 12 under the mixed rule, though both rules leave no shunts.
  - This is the model's version of the preprint's point that damaged cells don't just fail to relay, they damp their neighbours. It adds a twist: damping is only reversible while the damage is short-lived.
- **Topology decides which elimination mode pays off.**
  - Squeezing is cheap and fast while healthy cells surround most damaged ones, but it can't reach damaged cells in clusters, so it stalls with a quarter of the body still mute.
  - Invasion reaches everything but costs about three times the fuel.
  - Switching from invasion to squeezing once the network spans reaches spanning as fast as invasion at a third of the fuel. It stops at φ ≈ 0.83, comfortably above the function threshold, so regeneration is fully restored.
  - In this model, then, the preprint's mode switch is an efficient strategy. The prediction that squeezing would stall *before* percolation was wrong, because at a 1:1 random mix most damaged cells already have three healthy neighbours.

## Where it differs from the preprint, and why

- **There are no waves.** The preprint's ERK waves come from a delayed loop between stretch and signal in a vertex model. Our long-range channel is a chemical gradient. The comparison is about network topology, not wave physics.
- **The spanning midpoint is 0.625, not 0.593.** The sheet is a 2:1 strip, and spanning is measured along the long axis, which needs a higher occupancy at finite size. The preprint's 72% (95% spanning) is a similar finite-field quantity; they note it is not universal.
- **Voltage reach falls with damage (P1.6).** Every mute neighbour removes a path even for local current. Voltage reach still collapses far less than the gradient, which drops from 1.0 to 0.24, so the conclusion that the long-range channel is what percolates stands.

## Implementation choices not fixed in the design

- **Cut-offs for "working":** gradient ρ ≥ 0.8 and direction ≥ 0.8. These were set in code before the sweep.
- **Holes and clustered placement** were run on `sheet512` only, and `sheet2048` used 10 animals per φ, to fit the time budget. Holes turned out identical to insulators by construction.
- **Morphology ignores mute cells,** which cannot become heads. Fuel costs of elimination are taken from the attacker's next-hour fuel delivery.

## Reproduce

```bash
python -m proto_consciousness.percolation_study --phase a --workers 2   # about 3 h on two cores
python -m proto_consciousness.percolation_study --phase b --workers 2   # about 45 min
python -m pytest -q tests/test_percolation_study.py
```

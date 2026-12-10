# Selective one-hop insulation

The [inhibition experiment](transmitter-inhibition-study.md) found faster recovery under a capped, fast-decaying rule. Linear shunting remains the common receiver mechanism in this follow-up, which asks whether protecting a few predictive neighbor connections can improve warning without blanket upkeep.

This is a new simulation based on the reported one-hop idea. Its inputs, readout, and operating costs are specified here. It can be compared directly within the experiment.

## Design

One 24-cell body faces moving and stopped shortages, relocated contact damage, and six conditions inherited from the inhibition study. These include clean propagation, reversal, dropout, chemical background, local extra spikes, and bodywide bursts. A big local noise onset can also generate a false routed pulse. All chemical arms pay the same release tariff. A routed cell splits up to 65% of each release among eligible outgoing directed contacts, so installing additional links cannot create extra transmitter. Surviving routed arrivals are read one tick later. Extracellular and routed responses use the same linear inhibitory state. The ambient path also applies the spatial gate. Routed pulses can be read without a matching ambient spatial pattern at the recipient.

| Arm | Contact policy |
| --- | --- |
| Local | Tuned reserve buffering using local inlet |
| Uninsulated | Ambient chemical signaling with linear inhibition, without a protected path |
| Directed bare | Same directed contacts and one-tick latency as fixed sparse, with 30% delivery and no insulation upkeep |
| Blanket | All eligible directed neighbor contacts are insulated |
| Fixed sparse | One incoming contact per socket, with a fixed orientation preference |
| Random sparse | One incoming contact per socket, chosen by an independent random ranking |
| Predictive sparse | One incoming contact per socket, chosen by later local outcomes |
| Oracle | Perfect five-tick warning with the same preparation action |

The sparse arms have eight receiver sockets at the same seed-specific sites. Each predictive receiver pays to sample arrivals from candidate adjacent sources. It credits a report if shortage begins within the next five ticks and penalizes other reports. Credit updates only after those five ticks have elapsed. Wires are reviewed every sixteen ticks and require a minimum change in estimated value to switch. An initial installation and any replacement cost fuel. Sparse arms match occupancy and insulation upkeep by construction. The predictive arm pays separately for probes and any additional switching.

Upkeep is 0.0004 fuel per directed link per tick at the reference price. Price replay uses the same topology, release, receiver settings, and disturbance sequence at 0%, 25%, 50%, 100%, and 200% of that price. Installation, switching, and probing charges stay fixed. The ledger applies actual fuel costs. It does not estimate the effect by adding them back to the score. Only fuel availability changes during the replay because the action threshold uses the signal and current inlet shortage.

The default run has four tuning seeds, 16 held-out seeds, and six profiles. The threshold and reserve are tuned separately for each arm using calibration worlds and then frozen. The paired bootstrap treats each seed as a unit, averaging its profiles before resampling. Net score is evaluated alongside essential service, timely preparation, and false preparation. Warning counts are cell-ticks within five ticks before a shortage, rather than counts of distinct shortage events.

The model provides a fixed allocation of receiver sockets and a direction preference for the static control. Evidence can shift which incoming contacts occupy the predictive sockets. The assay measures local link selection under that budget. It does not infer spontaneous socket formation. The protected path tests direction and attenuation at a matched one-hop latency. It makes no claim about biological myelination.

## Results

Brackets give paired 95% bootstrap intervals.

| Arm | Score vs local | Essential service vs local | Timely preparations | False preparations | Insulation upkeep |
| --- | ---: | ---: | ---: | ---: | ---: |
| uninsulated | -0.57 [-0.61, -0.53] | -0.50 [-0.54, -0.46] | 0.22 | 0.03 | 0.000 |
| directed bare | -0.58 [-0.61, -0.55] | -0.53 [-0.57, -0.50] | 0.00 | 0.00 | 0.000 |
| blanket | -1.87 [-1.92, -1.82] | +0.06 [-0.05, +0.16] | 8.84 | 4.89 | 3.482 |
| fixed | -0.55 [-0.60, -0.51] | +0.33 [+0.23, +0.42] | 6.77 | 3.07 | 0.410 |
| random | -0.71 [-0.77, -0.66] | -0.20 [-0.31, -0.10] | 2.95 | 1.92 | 0.410 |
| predictive | -0.56 [-0.60, -0.52] | +0.32 [+0.19, +0.46] | 6.97 | 2.88 | 0.410 |
| oracle | +8.49 [+7.74, +9.25] | +40.13 [+37.20, +43.04] | 340.12 | 0.00 | 0.000 |

### Comparisons against other signaling policies

| Contrast | Score | Essential service |
| --- | ---: | ---: |
| blanket vs uninsulated | -1.30 [-1.36, -1.25] | +0.56 [+0.44, +0.68] |
| fixed vs uninsulated | +0.02 [-0.05, +0.08] | +0.83 [+0.70, +0.95] |
| random vs uninsulated | -0.14 [-0.18, -0.10] | +0.30 [+0.20, +0.40] |
| predictive vs uninsulated | +0.01 [-0.05, +0.07] | +0.82 [+0.67, +0.99] |
| predictive vs fixed | -0.01 [-0.04, +0.01] | -0.00 [-0.10, +0.07] |
| predictive vs random | +0.15 [+0.09, +0.22] | +0.52 [+0.38, +0.70] |
| predictive vs blanket | +1.31 [+1.27, +1.35] | +0.27 [+0.17, +0.36] |
| fixed vs directed bare | +0.03 [-0.03, +0.09] | +0.86 [+0.73, +0.98] |

### Same wiring and response at different prices

Each cell reports a *score difference versus local buffering*, not a measure of signal strength or fuel saved. Individual replay rows keep the timely and false preparation counts identical at all prices.

| Arm | Free upkeep | Quarter price | Half price | Reference price | Double price |
| --- | ---: | ---: | ---: | ---: | ---: |
| blanket | -0.23 [-0.28, -0.18] | -0.63 [-0.67, -0.59] | -1.04 [-1.08, -0.99] | -1.87 [-1.92, -1.82] | -3.62 [-3.69, -3.54] |
| fixed | -0.36 [-0.41, -0.32] | -0.41 [-0.45, -0.37] | -0.46 [-0.50, -0.42] | -0.55 [-0.60, -0.51] | -0.75 [-0.79, -0.71] |
| random | -0.52 [-0.57, -0.47] | -0.57 [-0.62, -0.52] | -0.62 [-0.67, -0.56] | -0.71 [-0.77, -0.66] | -0.90 [-0.96, -0.85] |
| predictive | -0.37 [-0.41, -0.32] | -0.42 [-0.46, -0.37] | -0.47 [-0.51, -0.42] | -0.56 [-0.60, -0.52] | -0.75 [-0.80, -0.71] |

Selective insulation reduced the expense of blanket coverage, and predictive selection improved essential service relative to a random allocation. Its net advantage over random allocation fell below the 0.25-unit reference margin. A fixed orientation performed about as well as adaptive selection. With the same contacts and latency, stronger delivery improved essential service over the bare directed path, with an unresolved net difference. Every insulation policy still fell below local buffering when replayed at zero upkeep. That result applies to these fixed thresholds and schedules; release, installation, and any probe or switching expense remain in the ledger. The oracle establishes a remaining opportunity for better warning.

The predictive arm spent 0.045 fuel units on probes and 0.007 on replacements during evaluation. It changed sources 4.55 times on average over the full episode. The maximum fuel ledger discrepancy across all arms and replays was 3.64e-12 units.

[Raw results](transmitter-selective-insulation-results.json.gz) include each profile and all cost replays.

## Reproduce

```bash
python -m proto_consciousness.transmitter_selective_insulation > selective-insulation.json
python -m pytest tests/test_transmitter_selective_insulation.py
```

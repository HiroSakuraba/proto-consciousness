# Nine-Test Validation Battery for the Unified Model Organism

Adapts nine classic diagnostic tests from the repository (`light_cone.py`, `repeated_lesion_study.py`, `front_transfer_study.py`, `phase_binding_study.py`, `emergent_waves.py`, `cell_history_study.py`, `internal_model_study.py`, `epistemic_tissue_study.py`, `split_evidence_study.py`) onto the conserved-fuel cellular organism (`16` held-out seeds `30000–30015`, locked settings, exact fuel conservation `max_ledger_error <= 2.37e-11`).

## Pillar A: Cognitive Light Cone (Michael Levin)

### Test 1: Operational Cognitive Light Cone Sweep (32/48/64 cells × `pace = 1, 2, 3`, gate `>= +2.5`)

Closed-loop adaptive adrenal priming (`run_adaptive_two_tier`, no pace oracle) clears **9 / 9** bins and beats the fixed 22-tick window in every bin (max ledger error `2.37e-11`):

| Bin | `local` | $\Delta$`ens_only` | $\Delta$`two_tier_fixed` | $\Delta$`two_tier_adaptive` |
| --- | ---: | ---: | ---: | ---: |
| `32cells_pace1` | 1719.70 | +2.91 | +5.35 | +5.40 |
| `32cells_pace2` | 1721.94 | +8.45 | +13.47 | +13.82 |
| `32cells_pace3` | 1724.28 | +7.55 | +7.48 | +7.61 |
| `48cells_pace1` | 2616.24 | +0.29 | +8.81 | +9.35 |
| `48cells_pace2` | 2619.61 | +8.11 | +10.88 | +12.34 |
| `48cells_pace3` | 2624.60 | +6.59 | +4.08 | +4.93 |
| `64cells_pace1` | 3450.80 | +3.82 | +19.99 | +22.40 |
| `64cells_pace2` | 3452.98 | +16.98 | +19.77 | +22.47 |
| `64cells_pace3` | 3450.99 | +15.88 | +12.53 | +14.79 |

### Test 2: Repeated Sequential Lesions (3 successive unseen lesions, max ledger error `1.36e-11`)
- `plastic_full` (`2143.84`, ess `1609.59`) vs. `static_ens` (`2093.22`): **+50.62 [+47.32, +54.00]** (`ΔEss = +125.90`)
- `plastic_full` vs. `static_two_tier` (`2117.48`): **+26.36 [+24.39, +28.37]** (`ΔEss = +60.63`)
- `plastic_full` vs. `uniform_gap` (`2139.55`): **+4.30 [+4.18, +4.41]** (`ΔEss = +1.87`)
- `plastic_full` vs. `yoked_gap` (`2126.67`): **+17.18 [+13.88, +20.56]** (`ΔEss = +35.86`)

### Test 3: Zero-Shot Unseen 64-Cell Strip ($16 \times 4$, `pace = 1`, full seam cut, max ledger error `2.18e-11`)
- `two_tier_adaptive` (`3478.33`) vs. `local` (`3456.47`): **+21.86 [+11.78, +31.84]** (`ΔEss = +129.93`)
- `two_tier_adaptive` vs. `ens_only` (`3459.87`): **+18.46 [+14.47, +22.60]** (`ΔEss = +50.96`)
- `plastic_full` (`3473.20`) vs. `ens_only`: **+13.33 [+9.88, +16.99]** (`ΔEss = +50.46`)

## Pillar B: Wave Dynamics (Earl K. Miller)

### Test 4: True Kuramoto Dual-Slot Phase Multiplexing (max ledger error `2.18e-11`)
- `phase_slots` (`2579.77`, `decode_acc = 1.000`) vs. `open_collision` (`2578.11`, `decode_acc = 0.499`): **+1.67 [+1.31, +2.07]** (`ΔEss = +3.40`)
- `phase_slots` vs. `shuffled_slots` (`2577.82`, `decode_acc = 0.477`): **+1.95 [+1.50, +2.50]** (`ΔEss = +6.02`)

### Test 5: Traveling-Wave Causality & Delta Anesthesia (max ledger error `2.00e-11`)
- `wave_two_tier` (`2601.90`) vs. `ens_only` (`2598.27`): **+3.62 [+2.43, +4.81]** (`ΔEss = +31.82`)
- `wave_two_tier` vs. `wave_scrambled` (`2600.45`): **+1.45 [+0.84, +2.10]** (`ΔEss = +8.19`)
- `wave_two_tier` vs. `wave_anesthesia` (`2597.04`): **+4.85 [+3.59, +6.11]** (`ΔEss = +32.12`)

### Test 6: Traveling-Wave Gate Selectivity Under Delta Perturbation
- `wake_open_gate_frac = 0.0802`, `delta_anesthesia_open_gate_frac = 0.0000`, `mean_gradient_advantage = +0.1413 rad`.

## Pillar C: Hidden Markov Blankets & Active Inference (Maxwell Ramstead / Friston)

### Test 7: Causal Belief Swap Across Forked Worlds (max ledger error `2.00e-11`)
- `intact_belief` (`2580.37`) vs. `swapped_belief` (`2578.51`): **+1.86 [+1.13, +2.63]** (`ΔEss = +5.07`)
- `intact_belief` vs. `null_belief` (`2574.79`): **+5.58 [+4.47, +6.63]** (`ΔEss = +34.77`)

### Test 8: Active Epistemic Probing (max ledger error `2.00e-11`)
- `active_epistemic` (`2580.90`, `probes = 8.56`) vs. `wait` (`2574.79`): **+6.11 [+4.95, +7.21]** (`ΔEss = +35.33`)
- `active_epistemic` vs. `always_broadcast` (`2576.75`): **+4.16 [+3.26, +5.03]** (`ΔEss = +9.10`)
- `active_epistemic` vs. `random` (`2578.35`): **+2.56 [+2.02, +3.12]** (`ΔEss = +7.00`)
- `active_epistemic` vs. `always_probe` (`2580.48`, `probes = 39.81`): **+0.43 [+0.33, +0.52]** (`ΔEss = +0.03`)

### Test 9: Split-Evidence Integration & Markov Blanket Clamping (max ledger error `2.00e-11`)
- `integrated_blanket` (`2602.09`) vs. `blanket_clamped` (`2597.01`): **+5.07 [+3.75, +6.39]** (`ΔEss = +32.94`)
- `integrated_blanket` vs. `single_half_only` (`2600.68`): **+1.41 [+0.66, +2.30]** (`ΔEss = +6.65`)
- `integrated_blanket` vs. `sham_corroboration` (`2598.14`): **+3.95 [+2.95, +4.89]** (`ΔEss = +22.02`)

## Reproduce

```bash
python -m proto_consciousness.trilogy_validation_battery --seeds 16 --format json > trilogy-validation-battery-results.json
python -m proto_consciousness.trilogy_validation_battery --seeds 16 --format text
python -m pytest tests/test_trilogy_validation_battery.py -q
```

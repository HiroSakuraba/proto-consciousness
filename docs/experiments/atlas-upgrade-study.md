# Atlas Biological Upgrades Study

Benchmarks three mechanisms from [docs/brain-cell-atlas.html](../brain-cell-atlas.html) on the conserved-fuel 48-cell organism (`16` held-out seeds `30000–30015`, locked settings, `max_ledger_error <= 2.37e-11`):

## Upgrade 1: Two-Timescale Adrenal Axis (Medullary Chromaffin + Adrenocortical)

Pairs fast, high-flux medullary chromaffin bursts (triggered only on acute $\ge 3$-column surges) with a slow, low-overhead adrenocortical mode (`CORTISOL_BROADCAST_COST = 0.04`, `2%` circulatory loss, `44`-tick window) for slow `pace = 3` fronts (`max_ledger_error = 2.37e-11`):

| Bin | $\Delta$`ens_only` | $\Delta$`medulla_only` | $\Delta$`dual_adrenal` |
| --- | ---: | ---: | ---: |
| `32cells_pace1` / `pace2` / `pace3` | +2.91 / +8.45 / +7.55 | +5.40 / +13.82 / +7.61 | +5.40 / +13.87 / +11.37 |
| `48cells_pace1` / `pace2` / `pace3` | +0.29 / +8.11 / +6.59 | +9.35 / +12.34 / +4.93 | +9.35 / +15.27 / +10.02 |
| `64cells_pace1` / `pace2` / `pace3` | +3.82 / +16.98 / +15.88 | +22.40 / +22.47 / +14.79 | +22.41 / +25.85 / +21.03 |

- `dual_vs_medulla_pace3`: **+5.03 (+4.35 to +5.67)**
- `dual_vs_ens_pace3`: **+4.14 (+3.74 to +4.49)**

## Upgrade 2: OPC Two-Stage Commitment + Microglial Pruning

Requires sustained focal tile depletion before differentiating a mature gap junction and prunes after 4 quiet ticks (`max_ledger_error = 2.09e-11`):
- **Healthy intact 48-cell sheet:** `opc_microglia` (`2601.26`, ess `1786.43`) recovers **+3.22 (+2.73 to +3.71)** over `hair_trigger_plastic` (`2598.03`), reducing the healthy-sheet upkeep gap vs. `static_two_tier` (`2602.65`) to `-1.39 (-1.65 to -1.10)`.
- **3-lesion sequential endurance:** `opc_microglia` (`2136.63`, ess `1593.39`) beats `static_two_tier` (`2117.48`) by **+19.15 (+13.45 to +24.33)** (`ΔEss = +44.43`), trading `-7.21 (-13.81 to -1.25)` vs. `hair_trigger_plastic` (`2143.84`) for the differentiation delay.

## Upgrade 3: TRN/L6 Predictive-Gain Shell + Continuous ACh / LC-NE + D1/D2

Replaces the discrete epistemic wrapper with continuous L6/TRN prediction errors, basal-forebrain ACh (expected uncertainty $\to$ paid remote probe), and LC-NE (unexpected uncertainty $\to$ D1 Go vs. D2 NoGo) (`max_ledger_error = 2.00e-11`):
- `trn_ach_lcne` (`2580.22`, ess `1781.87`, `8.56` probes) vs. `wait` (`2574.79`): **+5.43 (+4.37 to +6.46)** (`ΔEss = +34.01`)
- `trn_ach_lcne` vs. `always_broadcast` (`2576.75`): **+3.47 (+2.56 to +4.34)** (`ΔEss = +7.77`)
- `trn_ach_lcne` vs. `trn_ablate_ach` (`2576.75`, `0.00` probes): **+3.47 (+2.56 to +4.34)** (`ΔEss = +7.77`)
- `trn_ach_lcne` vs. `always_probe` (`2580.48`, `39.81` probes): **-0.26 (-0.46 to -0.06)** (`4.6x` fewer probes)

## Reproduce

```bash
python -m proto_consciousness.atlas_upgrade_study --seeds 16 --format json > atlas-upgrade-results.json
python -m proto_consciousness.atlas_upgrade_study --seeds 16 --format text
python -m pytest tests/test_atlas_upgrade_study.py -q
```

# Unified Trilogy Study: Earl K. Miller, Maxwell Ramstead, and Michael Levin

This study closes the three architectural gaps between the repo's oscillatory/workspace modules (`emergent_waves.py`, `inner_screen.py`) and the conserved-fuel cellular benchmarks ([cellular-mechanisms-study.md](cellular-mechanisms-study.md), [option5-two-tier-study.md](option5-two-tier-study.md)):

1. **Suite 1 (Earl K. Miller — Brain Waves & Spatial Computing):** Wires a live Kuramoto slow alpha/beta phase oscillator lattice (with beta–gamma push–pull and paid `WAVE_UPKEEP_COST = 0.0002`/cell-tick) directly into the 48-cell conserved sheet to compute `wave_gate` for `InnerScreenWorkspace`, tested against scrambled-phase (yoked) and slow planar delta-wave anesthesia (`ANESTHESIA_STRENGTH = 0.90`) controls.
2. **Suite 2 (Maxwell Ramstead — Inner Screen Attribution & Multi-Consumer Covert Action):** Injects 6 isolated single-tile internal brownouts (75% inlet drop for 6 ticks while neighbor tiles remain healthy) alongside crossing external fronts. `InnerScreenWorkspace` emits a structured `BroadcastRecord` driving two consumers: (a) spatially focused adrenal circulatory mobilization on `world_shock` only, and (b) cheap local tile-depot rescue on `internal_brownout` without burning the 30-tick adrenal refractory window.
3. **Suite 3 (Michael Levin — Plastic Gap-Junction Compartments & Zero-Shot Focal Lesion Detouring):** Replaces rigid isolated $2\times 2$ vascular tiles with activity-dependent astrocytic gap-junction conductances $G_{uv}(t)$ (`GAP_FLOW_LOSS = 0.04`, `GAP_UPKEEP_COST = 0.004`). Calibrated strictly on unlesioned 48-cell sheets (`seeds 0–3`), then locked and evaluated zero-shot on an unseen compound lesion (full 4/4 central seam cut + 80% vascular knockout in tiles 2 and 9).

All three suites use 4 calibration seeds (`0–3`) and 16 held-out evaluation seeds (`30000–30015`) across six profiles (`clean`, `noisy`, `reversed`, `background`, `extra`, `burst`) with exact fuel conservation.

## Suite 1 (Earl K. Miller): Kuramoto Waves + Delta-Anesthesia Dissociation

| Arm | Score | Essential | Timely warnings | False alarms | Ignitions | Circ mobilized | Order $R$ | Phase grad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ens_only` | 2598.21 | 1754.38 | 99.67 | 14.23 | 0.00 | 0.00 | 0.00 | 0.00 |
| `wave_anesthesia` | 2596.98 | 1754.08 | 99.67 | 14.23 | 0.00 | 0.00 | 1.00 | 0.05 |
| `wave_scrambled` | 2600.37 | 1777.43 | 99.67 | 14.23 | 2.41 | 99.83 | 0.73 | 0.19 |
| `wave_two_tier` | 2601.81 | 1785.81 | 99.67 | 14.23 | 2.82 | 131.70 | 0.73 | 0.19 |

- `wave_vs_ens_only`: score **+3.60 (+2.40 to +4.82)**, essential +31.43
- `wave_vs_scrambled`: score **+1.44 (+0.87 to +2.06)**, essential +8.38
- `wave_vs_anesthesia`: score **+4.83 (+3.54 to +6.14)**, essential +31.73
- `anesthesia_vs_ens_only`: score **-1.23 (-1.32 to -1.13)**, essential -0.30
- Max fuel ledger error: `2.18e-11`

## Suite 2 (Maxwell Ramstead): Brownout vs. World-Shock Attribution + Covert Action

| Arm | Score | Essential | World ignitions | Brownout attributions | Circ mobilized |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ens_only` | 2574.62 | 1748.03 | 0.00 | 0.00 | 0.00 |
| `ramstead_blind_broadcast` | 2577.57 | 1777.40 | 4.44 | 0.00 | 127.69 |
| `ramstead_yoked_attr` | 2578.44 | 1777.92 | 3.70 | 18.14 | 125.89 |
| `ramstead_no_covert` | 2578.66 | 1779.92 | 3.01 | 3.83 | 134.51 |
| `ramstead_full` | 2580.27 | 1782.93 | 3.01 | 3.83 | 135.77 |

- `ramstead_vs_ens_only`: score **+5.65 (+4.52 to +6.72)**, essential +34.90
- `ramstead_vs_blind_broadcast`: score **+2.70 (+2.29 to +3.08)**, essential +5.53
- `ramstead_vs_no_covert`: score **+1.61 (+1.37 to +1.86)**, essential +3.01
- `ramstead_vs_yoked_attr`: score **+1.83 (+1.19 to +2.51)**, essential +5.01
- Max fuel ledger error: `2.00e-11`

## Suite 3 (Michael Levin): Plastic Gap-Junction Compartments (Zero-Shot Focal Lesion)

| Arm | Score | Essential | Gap flow | Mean $G_{uv}$ |
| --- | ---: | ---: | ---: | ---: |
| `static_ens` | 2299.40 | 1615.62 | 0.00 | 0.00 |
| `static_two_tier` | 2318.81 | 1673.71 | 0.00 | 0.00 |
| `levin_yoked_gap` | 2343.28 | 1734.71 | 95.12 | 0.19 |
| `uniform_gap_two_tier` | 2346.78 | 1751.13 | 141.06 | 0.35 |
| `levin_plastic_full` | 2349.26 | 1751.31 | 137.70 | 0.19 |

- `levin_vs_static_ens`: score **+49.86 (+46.20 to +53.50)**, essential +135.69
- `levin_vs_static_two_tier`: score **+30.45 (+29.38 to +31.59)**, essential +77.60
- `levin_vs_uniform_gap`: score **+2.47 (+2.33 to +2.62)**, essential +0.18
- `levin_vs_yoked_gap`: score **+5.98 (+3.91 to +8.20)**, essential +16.60
- Max fuel ledger error: `1.55e-11`

## Reproduce

```bash
python -m proto_consciousness.unified_trilogy_study --seeds 16 --tuning-seeds 4 > unified-trilogy-results.json
python -m proto_consciousness.unified_trilogy_study --seeds 16 --tuning-seeds 4 --format text
python -m pytest tests/test_unified_trilogy_study.py -q
```

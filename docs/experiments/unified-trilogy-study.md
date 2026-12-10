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

## Suite 3b (Michael Levin): Bioelectric Control of the Gap-Junction Compartments

Suite 3's junctions follow a fuel-only rule: a tile-to-tile conductance $G_{uv}$ grows when the two tiles' glial stocks differ and decays otherwise. Suite 3b runs the voltage layer from [bioelectric-pattern-memory.md](bioelectric-pattern-memory.md) on the same 48 cells and lets it control those junctions. One trilogy tick is treated as one hour.

Energy flows both ways:

- **Fuel powers the pump.** Each cell pays for its Na/K pump out of its own fuel. The pump is 30% of a resting cell's essential budget, and its cost scales with the inward leak current it has to balance.
- **Short cells ration.** A cell short of fuel rations it across the pump and its other essential work alike, with no priority for the pump.
- **An underpaid pump depolarizes the cell.** It runs down the cell's ion gradients. Up to the resting share, pumping counts as essential work. Pumping beyond that share (a larger Na load) is booked as an extra cost.

Two new arms (the polarity signal is off on this sheet):

- **`levin_bio_gated`:** Suite 3's fuel rule still sets $G_{uv}$. Voltage gating then multiplies it by $\exp(-(\Delta V/25\,\text{mV})^2)$, averaged over the cell junctions that cross the tile boundary.
- **`levin_bio_replaced`:** there is no fuel rule. Each cell junction's connexin level follows how open voltage gating keeps it (24-tick time constant), and $G_{uv} = 0.35 \times$ the mean open fraction across the boundary.

Every arm is tuned on the unlesioned calibration sheets as in Suite 3; all chose reserve 0.14 and threshold 0.05. Each arm is then evaluated zero-shot on the same 96 held-out sheets under two lesions: the standard 80% vascular knockout in tiles 2 and 9, and a total (100%) knockout of the same tiles.

### Standard lesion (80% knockout)

| Arm | Score | Essential | Gap flow | Mean $G_{uv}$ |
| --- | ---: | ---: | ---: | ---: |
| `static_two_tier` | 2318.81 | 1673.71 | 0.00 | 0.00 |
| `uniform_gap_two_tier` | 2346.78 | 1751.13 | 141.06 | 0.35 |
| `levin_plastic_full` | 2349.26 | 1751.31 | 137.70 | 0.19 |
| `levin_bio_gated` | 2343.04 | 1739.93 | 133.50 | 0.19 |
| `levin_bio_replaced` | 2340.90 | 1739.68 | 131.35 | 0.34 |

- `bio_gated_vs_plastic`: score **-6.22 (-6.41 to -6.04)**, essential -11.38
- `bio_replaced_vs_uniform`: score **-5.89 (-6.19 to -5.60)**, essential -11.45
- `bio_replaced_vs_plastic`: score **-8.36 (-8.71 to -8.02)**, essential -11.62
- `bio_gated_vs_static`: score **+24.23 (+23.09 to +25.41)**, essential +66.22
- `bio_replaced_vs_static`: score **+22.09 (+20.95 to +23.29)**, essential +65.97
- Max fuel ledger error: `1.55e-11`

| Arm | Mean tile gate | Lesion cells depolarized | Other cells depolarized | Cell-ticks with pump underpaid |
| --- | ---: | ---: | ---: | ---: |
| `levin_bio_gated` | 0.98 | 1% | 0.5% | 7.2% |
| `levin_bio_replaced` | 0.98 | 1% | 0.5% | 7.7% |

### Total lesion (100% knockout)

| Arm | Score | Essential | Gap flow | Mean $G_{uv}$ |
| --- | ---: | ---: | ---: | ---: |
| `static_two_tier` | 2204.05 | 1562.92 | 0.00 | 0.00 |
| `uniform_gap_two_tier` | 2255.11 | 1679.21 | 157.54 | 0.35 |
| `levin_plastic_full` | 2257.65 | 1679.49 | 154.42 | 0.19 |
| `levin_bio_gated` | 2212.99 | 1588.73 | 58.37 | 0.19 |
| `levin_bio_replaced` | 2199.13 | 1565.45 | 33.16 | 0.22 |

- `bio_gated_vs_plastic`: score **-44.66 (-47.89 to -41.58)**, essential -90.76
- `bio_replaced_vs_uniform`: score **-55.98 (-58.48 to -53.66)**, essential -113.76
- `bio_replaced_vs_plastic`: score **-58.52 (-61.17 to -56.03)**, essential -114.04
- `bio_gated_vs_static`: score **+8.94 (+5.30 to +12.89)**, essential +25.82
- `bio_replaced_vs_static`: score **-4.92 (-5.43 to -4.38)**, essential +2.54
- Max fuel ledger error: `1.64e-11`

| Arm | Mean tile gate | Lesion cells depolarized | Other cells depolarized | Cell-ticks with pump underpaid |
| --- | ---: | ---: | ---: | ---: |
| `levin_bio_gated` | 0.75 | 63% | 0.8% | 16.3% |
| `levin_bio_replaced` | 0.67 | 92% | 1.2% | 16.2% |

### What this shows

- **Partial lesion:** the lesion keeps enough fuel, through junctions and the circulation, that its pumps almost never fail (under 1% of lesion cells depolarize), and the gates stay about 98% open. The bioelectric arms still score 6–8 points below their fuel-only counterparts.
  - Part of that gap is slightly less gap flow.
  - Part comes from cells that ran short and ran their gradients down. They then do less pump work, which the score counts as less essential work.
- **Total lesion:** the starving tiles cannot pay for their pumps. 63–92% of their cells depolarize, and voltage gating closes the junctions around them.
  - Rescue flow falls from 154 (fuel rule) to 58 (gated) and 33 (replaced).
  - Essential work falls by 91–114, most of the benefit junctions gave over the static two-tier arm. The replaced arm ends up slightly below static.
- **The physics shuts out rescue, and nothing else here can reopen it.** This is the conflict the arms were set up to expose. Voltage-gated connexins close between cells whose voltages differ, and a dying tile is exactly such a cell. Biologically, that closure is usually read as protective: injured cells are sealed off so their contents, Ca²⁺ and death signals do not spread. This fuel-only benchmark rewards supply and has no spreading damage, so it sees only the cost.
- **Next steps:** a fairer test would add a harm that travels through open junctions. Another would be a rescue rule in which healthy tiles keep junctions toward a starving neighbour open.
- **Caveats:**
  - The voltage gate uses the reduced model's 25 mV scale.
  - Astrocyte syncytium voltage is represented by the cells' own voltages.
  - The pump fraction (30%) and the connexin time constant (24 ticks) were set once, not tuned.

## Reproduce

```bash
python -m proto_consciousness.unified_trilogy_study --seeds 16 --tuning-seeds 4 > unified-trilogy-results.json
python -m proto_consciousness.unified_trilogy_study --seeds 16 --tuning-seeds 4 --format text
python -m proto_consciousness.unified_trilogy_study --suite levin_bio --seeds 16 --tuning-seeds 4   # Suite 3b, about 20 min
python -m pytest tests/test_unified_trilogy_study.py -q
```

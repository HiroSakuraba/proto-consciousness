# Cellular mechanisms grounded in the Brain Cell Atlas

This study extends [transmitter-reserve-study.md](transmitter-reserve-study.md) with four local, fuel-conserved cellular mechanisms motivated by [docs/brain-cell-atlas.html](../brain-cell-atlas.html):

1. **Linear shunting E/I + spatial concordance gating** (PVALB/SST inhibition + VIP disinhibition).
2. **Activity-dependent 1-hop orthodromic myelination** (oligodendrocyte myelin reinforced on shortage-preceding edges).
3. **Tiled 2×2 astrocyte/neurovascular depot** with 2-tick hemodynamic lag and anticipatory vasoactive coupling.
4. **Presynaptic eligibility-gated metabotropic plasticity ($\eta$)** restricting online updates strictly to active bins (`bin > 0`).

All suites use 4 calibration seeds and 16 held-out seeds (`30000–30015`) across six profiles (`clean`, `noisy`, `reversed`, `background`, `extra`, `burst`) with matched expected noise amplitude (`0.035` per cell-tick) in `background`, `extra`, and `burst`. Fuel accounting is conserved across release, myelin upkeep, vasoactive/metabotropic signaling, transfer loss, carrying cost, and depot storage.

## Suite 1: Shunting E/I and Activity-Dependent 1-Hop Myelination

### 24-cell (6×4) sheet

| Arm | Score | Essential | Timely warnings | False alarms | Upkeep |
| --- | ---: | ---: | ---: | ---: | ---: |
| `local` | 1296.09 | 839.79 | 0.0 | 0.0 | 0.00 |
| `diffusive_ei` | 1296.25 | 842.51 | 23.4 | 10.4 | 0.00 |
| `uniform_1hop` | 1295.28 | 842.69 | 28.8 | 10.4 | 2.54 |
| `adaptive_1hop` | 1296.28 | 842.87 | 27.5 | 10.1 | 0.26 |
| `yoked_random_1hop` | 1296.15 | 842.63 | 26.0 | 9.9 | 0.38 |
| `block_disinhibit` | 1292.87 | 848.10 | 46.2 | 72.7 | 0.26 |
| `block_shunt` | 1245.49 | 880.98 | 275.5 | 1849.0 | 0.26 |
| `oracle` | 1305.04 | 882.30 | 365.8 | 0.0 | 0.00 |

- `adaptive_1hop_vs_local`: score **+0.19 (+0.00 to +0.38)**, essential +3.08 (+2.68 to +3.52)
- `adaptive_1hop_vs_uniform_1hop`: score **+1.00 (+0.98 to +1.03)**, essential +0.18 (+0.13 to +0.25)
- `adaptive_1hop_vs_yoked_random`: score **+0.13 (+0.11 to +0.16)**, essential +0.25 (+0.19 to +0.32)
- `adaptive_1hop_vs_diffusive_ei`: score **+0.03 (-0.03 to +0.09)**, essential +0.37 (+0.21 to +0.53)
- `adaptive_1hop_vs_block_disinhibit`: score **+3.42 (+3.02 to +3.82)**, essential -5.23 (-5.64 to -4.84)
- `adaptive_1hop_vs_block_shunt`: score **+50.80 (+49.01 to +52.39)**, essential -38.11 (-41.22 to -35.01)
- `background_adaptive_vs_diffusive`: score **+1.67 (+1.41 to +1.95)**, essential +5.60 (+4.97 to +6.25)
- Max fuel ledger error: `1.00e-11`

### 48-cell (12×4, fast front `pace = 2`) sheet

| Arm | Score | Essential | Timely warnings | False alarms | Upkeep |
| --- | ---: | ---: | ---: | ---: | ---: |
| `local` | 2585.53 | 1670.14 | 0.0 | 0.0 | 0.00 |
| `diffusive_ei` | 2589.12 | 1682.11 | 67.3 | 14.4 | 0.00 |
| `uniform_1hop` | 2589.46 | 1688.15 | 103.6 | 14.6 | 5.68 |
| `adaptive_1hop` | 2591.44 | 1688.22 | 99.7 | 14.2 | 0.70 |
| `yoked_random_1hop` | 2591.11 | 1687.67 | 97.1 | 14.0 | 0.99 |
| `block_disinhibit` | 2583.44 | 1696.21 | 120.5 | 132.9 | 0.70 |
| `block_shunt` | 2488.23 | 1744.11 | 483.5 | 3641.3 | 0.70 |
| `oracle` | 2605.04 | 1756.80 | 721.2 | 0.0 | 0.00 |

- `adaptive_1hop_vs_local`: score **+5.91 (+4.30 to +7.46)**, essential +18.07 (+13.90 to +21.86)
- `adaptive_1hop_vs_uniform_1hop`: score **+1.98 (+1.90 to +2.06)**, essential +0.06 (-0.14 to +0.24)
- `adaptive_1hop_vs_yoked_random`: score **+0.33 (+0.24 to +0.42)**, essential +0.55 (+0.37 to +0.75)
- `adaptive_1hop_vs_diffusive_ei`: score **+2.32 (+1.76 to +2.84)**, essential +6.11 (+4.68 to +7.42)
- `adaptive_1hop_vs_block_disinhibit`: score **+8.00 (+6.38 to +9.64)**, essential -7.99 (-9.35 to -6.57)
- `adaptive_1hop_vs_block_shunt`: score **+103.20 (+96.95 to +109.75)**, essential -55.89 (-66.11 to -44.97)
- `background_adaptive_vs_diffusive`: score **+8.78 (+6.71 to +10.76)**, essential +21.83 (+16.94 to +26.47)
- Max fuel ledger error: `2.18e-11`

## Suite 2: Tiled Astrocyte / Neurovascular Layer (48 cells)

| Arm | Score | Essential | Timely warnings | False alarms | Glial delivered |
| --- | ---: | ---: | ---: | ---: | ---: |
| `local` | 2585.53 | 1670.14 | 0.0 | 0.0 | 0.0 |
| `adaptive_1hop` | 2591.44 | 1688.22 | 99.7 | 14.2 | 0.0 |
| `nv_passive` | 2593.65 | 1738.17 | 0.0 | 0.0 | 115.3 |
| `nv_coupled` | 2598.21 | 1754.38 | 99.7 | 14.2 | 125.0 |
| `nv_yoked_shift` | 2594.80 | 1750.54 | 99.7 | 14.2 | 144.4 |
| `nv_oracle` | 2589.12 | 1782.93 | 721.2 | 0.0 | 198.3 |

- `nv_coupled_vs_local`: score **+12.68 (+4.39 to +20.32)**, essential +84.24 (+67.01 to +100.08)
- `nv_coupled_vs_adaptive_1hop`: score **+6.77 (+0.20 to +12.86)**, essential +66.17 (+53.18 to +78.12)
- `nv_coupled_vs_nv_passive`: score **+4.56 (+3.33 to +5.75)**, essential +16.21 (+12.33 to +19.78)
- `nv_coupled_vs_nv_yoked_shift`: score **+3.41 (+2.91 to +3.86)**, essential +3.85 (+2.91 to +4.76)
- `nv_passive_vs_local`: score **+8.12 (+1.17 to +14.53)**, essential +68.03 (+54.81 to +80.22)
- Max fuel ledger error: `2.18e-11`

## Suite 3: Presynaptic Eligibility-Gated Metabotropic Plasticity

### Standard 24-cell (6×4) sheet across 6 profiles

| Arm | Score | Essential | Timely warnings | False alarms |
| --- | ---: | ---: | ---: | ---: |
| `local` | 1296.09 | 839.79 | 0.0 | 0.0 |
| `base_rate` | 1295.49 | 846.11 | 36.5 | 38.8 |
| `ei_rate_frozen` | 1295.89 | 841.47 | 16.6 | 5.0 |
| `ei_rate_elig_eta` | 1296.02 | 841.99 | 20.4 | 6.5 |
| `ei_rate_unelig_eta` | 1260.51 | 857.42 | 86.5 | 988.5 |
| `ei_rate_yoked_eta` | 1295.90 | 841.52 | 17.0 | 5.1 |
| `oracle` | 1305.04 | 882.30 | 365.8 | 0.0 |

- `elig_eta_vs_unelig_eta`: score **+35.51 (+32.16 to +39.10)**, essential -15.42 (-16.71 to -14.04)
- `elig_eta_vs_frozen`: score **+0.14 (+0.10 to +0.18)**, essential +0.52 (+0.40 to +0.66)
- `elig_eta_vs_yoked_eta`: score **+0.13 (+0.09 to +0.16)**, essential +0.48 (+0.37 to +0.59)
- `elig_eta_vs_base_rate`: score **+0.54 (+0.04 to +1.10)**, essential -4.11 (-5.35 to -2.81)
- `reversed_elig_eta_vs_frozen`: score **+0.32 (+0.24 to +0.41)**, essential +1.05 (+0.81 to +1.32)
- `reversed_elig_eta_vs_base_rate`: score **+1.31 (+0.38 to +2.23)**, essential -5.44 (-6.87 to -3.97)
- Max fuel ledger error: `8.64e-12`

### Unseen 8×3 geometry + compound shock (locked settings)

| Arm | Score | Essential | Timely warnings | False alarms |
| --- | ---: | ---: | ---: | ---: |
| `local` | 1265.21 | 828.72 | 0.0 | 0.0 |
| `base_rate` | 1265.90 | 837.68 | 52.7 | 50.3 |
| `ei_rate_frozen` | 1264.75 | 829.47 | 13.1 | 0.9 |
| `ei_rate_elig_eta` | 1265.21 | 830.80 | 23.4 | 2.1 |
| `ei_rate_unelig_eta` | 1228.93 | 853.32 | 109.9 | 1069.1 |
| `ei_rate_yoked_eta` | 1264.90 | 829.91 | 16.6 | 1.1 |
| `oracle` | 1276.67 | 885.29 | 498.9 | 0.0 |

- `elig_eta_vs_frozen`: score **+0.46 (+0.27 to +0.66)**, essential +1.34 (+0.83 to +1.87)
- `elig_eta_vs_yoked_eta`: score **+0.31 (+0.19 to +0.44)**, essential +0.90 (+0.57 to +1.24)
- `elig_eta_vs_unelig_eta`: score **+36.28 (+33.31 to +39.54)**, essential -22.52 (-27.32 to -17.61)
- `elig_eta_vs_local`: score **-0.00 (-0.13 to +0.14)**, essential +2.09 (+1.55 to +2.67)
- Max fuel ledger error: `8.19e-12`

## Reproduce

```bash
python -m proto_consciousness.cellular_mechanisms_study > cellular-mechanisms-results.json
python -m pytest tests/test_cellular_mechanisms_study.py -q
```

Archived output: [cellular-mechanisms-results.json.gz](cellular-mechanisms-results.json.gz).

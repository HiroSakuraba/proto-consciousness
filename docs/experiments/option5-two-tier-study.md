# Option 5 (v2): Two-tier ENS, `InnerScreenWorkspace`, and Adrenal Circulatory Mobilization

This study extends [cellular-mechanisms-study.md](cellular-mechanisms-study.md) with a conserved-fuel two-tier autonomic architecture motivated by [docs/brain-cell-atlas.html](../brain-cell-atlas.html):

1. **Local ENS tier:** `adaptive_1hop` shunting E/I signaling coupled to $2 \times 2$ astrocyte/neurovascular depots with a preserved 2-tick hemodynamic lag. Local vasoactive thresholds remain untouched during global priming so systemic broadcast does not inflate false alarms.
2. **Global escalation tier (`InnerScreenWorkspace`):** Crossing fronts emit a paid vagal `PatchProposal` (`VAGAL_ESCALATION_COST = 0.02`); workspace ignition triggers a one-shot systemic adrenal broadcast (`ADRENAL_BROADCAST_COST = 0.24`, `ADRENAL_REFRACTORY = 30`, `ADRENAL_WINDOW = 22`, zero tonic burn).
3. **Adrenal-medulla circulatory mobilization:** During the 22-tick primed window, quiet $2 \times 2$ vascular tiles above 45% of `tile_cap` export up to `CIRC_MAX_TRANSFER = 0.60` fuel/tile/tick into circulation (`CIRC_LOSS = 0.05`) to refill active or depleted tiles (`world.shortage | requested`), bridging both local depot depletion and full-seam partitions.

Both arenas use 4 calibration seeds (`0–3`) and 16 held-out seeds (`30000–30015`) across six profiles (`clean`, `noisy`, `reversed`, `background`, `extra`, `burst`) on a 48-cell ($12 \times 4$, `pace = 2`) sheet.

## Arena A: Standard 48-Cell Sheet (2/4 seam cuts)

| Arm | Score | Essential | Timely warnings | False alarms | Ignitions | Circ mobilized | Glial delivered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nv_passive` | 2593.65 | 1738.17 | 0.0 | 0.0 | 0.00 | 0.0 | 115.3 |
| `ens_only` | 2598.21 | 1754.38 | 99.7 | 14.2 | 0.00 | 0.0 | 125.0 |
| `adrenal_always` | 2599.93 | 1783.39 | 99.7 | 14.2 | 5.00 | 130.9 | 231.5 |
| `two_tier_yoked_adrenal` | 2599.16 | 1765.20 | 99.7 | 14.2 | 2.88 | 50.3 | 165.3 |
| `two_tier_no_ens` | 2599.58 | 1770.28 | 0.0 | 0.0 | 2.88 | 126.6 | 220.9 |
| `two_tier_full` | 2602.64 | 1786.57 | 99.7 | 14.2 | 2.88 | 134.0 | 239.1 |

- `two_tier_vs_nv_passive`: score **+8.99 (+6.82 to +11.16)**, essential +48.40 (+37.58 to +58.68)
- `two_tier_vs_ens_only`: score **+4.43 (+3.24 to +5.62)**, essential +32.19 (+25.00 to +39.23)
- `two_tier_vs_adrenal_always`: score **+2.71 (+2.32 to +3.10)**, essential +3.19 (+2.48 to +3.87)
- `two_tier_vs_yoked_adrenal`: score **+3.48 (+2.53 to +4.38)**, essential +21.37 (+17.90 to +24.65)
- `two_tier_vs_no_ens`: score **+3.06 (+2.23 to +3.86)**, essential +16.29 (+12.49 to +19.85)
- `clean_two_tier_vs_ens_only`: score **+4.31 (+3.10 to +5.49)**, essential +32.08 (+24.95 to +39.08)
- `noisy_two_tier_vs_ens_only`: score **+4.66 (+3.45 to +5.89)**, essential +32.36 (+25.13 to +39.44)
- Max fuel ledger error: `2.18e-11`

## Arena B: Partitioned 48-Cell Sheet (Full 4/4 seam cut between columns 5 and 6)

| Arm | Score | Essential | Timely warnings | False alarms | Ignitions | Circ mobilized | Glial delivered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nv_passive` | 2593.08 | 1737.09 | 0.0 | 0.0 | 0.00 | 0.0 | 115.3 |
| `ens_only` | 2596.95 | 1751.01 | 87.9 | 13.7 | 0.00 | 0.0 | 123.5 |
| `adrenal_always` | 2599.42 | 1780.90 | 87.9 | 13.7 | 5.00 | 129.9 | 228.8 |
| `two_tier_yoked_adrenal` | 2598.09 | 1761.98 | 87.9 | 13.7 | 2.88 | 49.8 | 163.4 |
| `two_tier_no_ens` | 2599.11 | 1769.43 | 0.0 | 0.0 | 2.88 | 126.6 | 220.9 |
| `two_tier_full` | 2602.11 | 1784.09 | 87.9 | 13.7 | 2.88 | 133.0 | 236.4 |

- `two_tier_vs_nv_passive`: score **+9.04 (+6.86 to +11.20)**, essential +47.00 (+36.45 to +57.01)
- `two_tier_vs_ens_only`: score **+5.16 (+3.83 to +6.49)**, essential +33.08 (+25.64 to +40.30)
- `two_tier_vs_adrenal_always`: score **+2.69 (+2.30 to +3.09)**, essential +3.19 (+2.48 to +3.87)
- `two_tier_vs_yoked_adrenal`: score **+4.02 (+3.02 to +4.96)**, essential +22.11 (+18.55 to +25.44)
- `two_tier_vs_no_ens`: score **+3.00 (+2.19 to +3.76)**, essential +14.66 (+11.26 to +17.80)
- `clean_two_tier_vs_ens_only`: score **+5.02 (+3.69 to +6.33)**, essential +32.92 (+25.52 to +40.10)
- `noisy_two_tier_vs_ens_only`: score **+5.39 (+4.05 to +6.76)**, essential +33.27 (+25.80 to +40.58)
- Max fuel ledger error: `2.18e-11`

## Reproduce

```bash
python -m proto_consciousness.option5_two_tier_study > option5-two-tier-results.json
python -m proto_consciousness.option5_two_tier_study --format text
python -m pytest tests/test_option5_two_tier_study.py -q
```

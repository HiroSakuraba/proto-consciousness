# Mitochondrial Dynamics Study: Miro $\text{Ca}^{2+}$-Anchoring & Astrocytic TNT Rescue

Extends the conserved-fuel 48-cell partitioned organism (`make_partitioned_large_environment`) with a conserved **organelle capacity** pool (`cell_mito`, `glial_mito`) under an acute focal ischemic hit (`72%` mitochondrial loss in 4 central tiles straddling the 4/4 severed seam at `ISCHEMIA_TICK = EVALUATE + 10`):

1. **Mitochondrial ATP-conversion ceiling:** Usable ATP conversion per tick is gated by `ESSENTIAL * min(1.25, 0.20 + 0.80 * cell_mito)`. Fuel alone cannot rescue organelle-damaged cells.
2. **Miro / KIF5 $\text{Ca}^{2+}$-anchored migration:** Un-anchored healthy cells (`cell_mito > 0.85`) pay `MITO_MOVE_COST = 0.008` in fuel to export mitochondria toward needy neighbors along intact links; stressed/warned cells ($\text{high } \text{Ca}^{2+}$) uncouple the motor and anchor mitochondria on-site.
3. **Astrocytic TNT organelle rescue:** $2\times 2$ astrocyte tiles pay `TNT_FUEL_COST = 0.015` to transfer functional glial mitochondria directly into distressed cells (`cell_mito < 0.90`), crossing the severed neuronal seam.

## 16-Seed Results (`30000–30015`, 3 profiles, max fuel & organelle error `6.00e-11`)

| Arm | Score | Essential | Miro moved | TNT moved |
| --- | ---: | ---: | ---: | ---: |
| `static_no_mito` | 2170.46 | 1464.24 | 0.00 | 0.00 |
| `miro_only` | 2230.77 | 1475.72 | 27.40 | 0.00 |
| `mito_yoked` | 2439.49 | 1657.00 | 114.48 | 7.11 |
| `uniform_diff` | 2534.79 | 1774.56 | 9.93 | 6.24 |
| `mito_full` | 2562.50 | 1738.56 | 34.95 | 9.94 |

- `mito_full_vs_static`: score **+392.04 (+383.78 to +400.56)**, essential +274.32
- `mito_full_vs_miro_only`: score **+331.73 (+318.64 to +344.93)**, essential +262.84
- `mito_full_vs_yoked`: score **+123.02 (+110.08 to +135.64)**, essential +81.56
- `mito_full_vs_uniform_diff`: score **+27.71 (+23.97 to +31.85)**, essential -36.00
- `miro_only_vs_static`: score **+60.31 (+55.00 to +65.55)**, essential +11.48

## Reproduce

```bash
python -m proto_consciousness.mitochondrial_dynamics_study --seeds 16 --format json > mitochondrial-dynamics-results.json
python -m proto_consciousness.mitochondrial_dynamics_study --seeds 16 --format text
python -m pytest tests/test_mitochondrial_dynamics_study.py -q
```

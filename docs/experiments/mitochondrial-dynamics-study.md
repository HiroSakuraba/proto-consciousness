# Mitochondrial Dynamics Study: Miro $\text{Ca}^{2+}$-Anchoring & Astrocytic TNT Rescue

Extends the conserved-fuel 48-cell partitioned organism (`make_partitioned_large_environment`) with a conserved **organelle capacity** pool (`cell_mito`, `glial_mito`) under an acute focal ischemic hit (`72%` mitochondrial loss in 4 central tiles straddling the 4/4 severed seam at `ISCHEMIA_TICK = EVALUATE + 10`):

1. **Mitochondrial ATP-conversion ceiling:** Usable ATP conversion per tick is gated by `ESSENTIAL * min(1.25, 0.20 + 0.80 * cell_mito)`. Fuel alone cannot rescue organelle-damaged cells.
2. **Miro / KIF5 $\text{Ca}^{2+}$-anchored migration:** Un-anchored healthy cells (`cell_mito > 0.85`) pay `MITO_MOVE_COST = 0.008` in fuel to export mitochondria toward needy neighbors along intact links; stressed/warned cells ($\text{high } \text{Ca}^{2+}$) uncouple the motor and anchor mitochondria on-site.
3. **Astrocytic TNT organelle rescue:** $2\times 2$ astrocyte tiles pay `TNT_FUEL_COST = 0.015` to transfer functional glial mitochondria directly into distressed cells (`cell_mito < 0.90`), crossing the severed neuronal seam.

## Physiology

`run_mitochondrial_trial(..., physiology=...)` now has two modes.

- `bioenergetic` (default): ATP service comes from tables of the calibrated
  single-cell model in [mitochondrial-bioenergetics.md](mitochondrial-bioenergetics.md)
  (`bioenergetic_tissue.py`). Mitochondrial mass sets oxidative capacity, a
  shortfall falls back on glycolysis at 2 ATP per glucose, and every cell pays
  proton-leak fuel even when idle. Fuel is scaled so the reference cell
  serving its essential load burns exactly `ESSENTIAL`, as before.
- `linear`: the original ceiling `ESSENTIAL * min(1.25, 0.20 + 0.80 * cell_mito)`
  with 1:1 fuel-to-service conversion. It reproduces the table below exactly.

## Bioenergetic results (16 seeds, `30000–30015`, 3 profiles, max fuel & organelle error `1.46e-11`)

| Arm | Score | Essential | Miro moved | TNT moved |
| --- | ---: | ---: | ---: | ---: |
| `static_no_mito` | 1973.40 | 1612.59 | 0.00 | 0.00 |
| `miro_only` | 2067.33 | 1715.98 | 27.40 | 0.00 |
| `mito_yoked` | 2228.63 | 1774.54 | 114.48 | 7.11 |
| `uniform_diff` | 2292.42 | 1777.02 | 9.93 | 6.24 |
| `mito_full` | 2284.32 | 1778.05 | 34.95 | 9.94 |

| Contrast | Linear Δscore | Bioenergetic Δscore (95% CI) | Bioenergetic Δessential |
| --- | ---: | ---: | ---: |
| `mito_full_vs_static` | +392.04 | +310.92 (+308.59 to +313.01) | +165.45 |
| `mito_full_vs_miro_only` | +331.73 | +216.99 (+210.68 to +222.98) | +62.06 |
| `mito_full_vs_yoked` | +123.02 | +55.69 (+48.32 to +62.92) | +3.50 |
| `mito_full_vs_uniform_diff` | +27.71 | −8.10 (−10.01 to −6.42) | +1.02 |
| `miro_only_vs_static` | +60.31 | +93.93 (+89.94 to +98.38) | +103.39 |

What changed. Real cells carry a large mitochondrial reserve, so a cell that
loses most of its mitochondria can still cover essential work by running its
remaining mitochondria harder and leaning on glycolysis. It does so at a large
fuel cost: a cell left with 28% of its mitochondria needs about 3.4× the fuel
for the same essential work. Essential service across the three transfer arms
is now nearly identical (1774–1778), so their score differences are fuel.
Targeted transfer no longer beats blind diffusion (−8.1). Uniform diffusion
moves far less material (Miro 9.9 vs 35.0 units), and once a recipient clears
its threshold, more mitochondria buy it little while adding proton-leak cost;
I have not separated transport fuel from leak fuel to confirm which dominates.
The Miro-only gain over static grows (+94 vs +60), consistent with restored
mitochondria saving glycolytic fuel in thinned cells.

## Original linear results (16-seed, `30000–30015`, 3 profiles, max fuel & organelle error `6.00e-11`)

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
python -m proto_consciousness.mitochondrial_dynamics_study --seeds 16 --physiology linear
python -m pytest tests/test_mitochondrial_dynamics_study.py -q
```

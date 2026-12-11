# Option C Hybrid Bridge: BETSE-Calibrated Surrogate & Live BETSE 1.5 Co-Simulation

Modules: `src/proto_consciousness/bioelectric.py` (`g_ec`, `BIO_BETSE`, `g_lig`/`BIO_PARACRINE`), `src/proto_consciousness/betse_bridge.py`  
Tests: `tests/test_betse_bridge.py`, `tests/test_bioelectric.py`  
Results JSON: `docs/experiments/betse-hybrid-results.json.gz`, `docs/experiments/betse-plastic-gj-results.json.gz`, `docs/experiments/betse-paracrine-relay-results.json.gz`

## Architecture

Instead of forking BETSE or slowing down multi-day `proto-consciousness` sweeps, this hybrid bridge connects the two codebases at two clean boundaries:

1. **Opt-in BETSE-calibrated surrogate (`BIO_BETSE` and `BIO_PARACRINE` in `bioelectric.py`):**
   - Adds `g_ec: float = 0.0` (extracellular ephaptic coupling unaffected by gap-junction block) and opt-in wireless ion-channel paracrine relay (`g_lig: float = 0.0`, `e_lig`, `v_rel`, `d_m`, `m`), leaving `BIO` defaults bit-identical.
   - `BIO_BETSE` calibrates `g_kir = 1.0`, `g_kleak = 0.50`, `g_leak = 1.13`, `pump = 41.0 mV/s`, `tau_gradient_s = 12000.0 s`, and `g_ec = 0.45` against `docs/experiments/bioelectric-betse-crosscheck.json`.
2. **Zero-fork live BETSE 1.5 co-simulation (`betse_bridge.py`):**
   - Hooks into BETSE's `SimRunner(p, callbacks=SimCallbacksBC)` loop at every sampled step (`progressed_next()`), stepping `TissueEnergetics` (`bioenergetic_tissue.py`) and conserved-fuel transfers live, writing `sim.NaKATP_block`, `sim.gj_block`, and `sim.Dm_scheduled` per membrane and reading back real Nernst–Planck `sim.vm_ave` on a ~66–72 cell Voronoi cluster with `Kir2p1` and extracellular space enabled.
   - For voltage-gated gap junctions (`bio_gated`), wraps `sim.gj_funk.run` cleanly at runtime to separate the unblocked Harris et al. (1983) voltage gate $g_v(t)$ from `sim.gj_block`, avoiding an upstream BETSE 1.5 quirk where `Gap_Junction.run()` multiplies `sim.gjopen = sim.gj_block * sim.gjopen` in place on every `dt = 5 ms` substep.

## Verification Results

### 1. Surrogate vs. BETSE 1.5 Cross-Check

| Check | `BIO` (original) | `BIO_BETSE` (surrogate) | BETSE 1.5 Reference |
| --- | --- | --- | --- |
| 5 s pump-block jump error | `31.18 mV` | `3.64 mV` | `+33.10 mV` (`-66.4 -> -33.3 mV`) |
| Insular patch ring-1 shift | `0.00 mV` | `+11.60 mV` | `+15.0 mV` (`-65.4 -> -50.4 mV`) |

### 2. Live BETSE 1.5 Co-Simulation (68 Cells, `Kir2p1`, Extracellular Space On)

| Arm | Lesion Mean $V_{\text{mem}}$ (t = 20 s) | Neighbor Mean $V_{\text{mem}}$ | Fuel Ledger Error |
| --- | --- | --- | --- |
| `control` | `-68.38 mV` (whole-cluster mean) | baseline | `0.0` |
| `focal_brownout` (left 25% fuel ×0.02 at t >= 5 s) | `+15.58 mV` depolarized vs. control | `+6.90 mV` spread to healthy neighbors | `0.0` |
| `brownout_with_fuel_rescue` (conserved donor transfer) | `15.55 mV` polarization restored (`-68.36 mV` mean) | restored | `0.0` |

### 3. Live BETSE 1.5 Plastic Gap-Junction Compartments (Suite 3b Analogue)

Local conserved fuel diffusion over the actual BETSE Voronoi neighbor graph under a 95% focal fuel knockout on the left 25% of cells (`t >= 4 s`, `sim_time_s = 24 s`, `Kir2p1`, extracellular space enabled):

| Arm | Cells | Post-Lesion Essential ATP | Lesion $V_{\text{mem}}$ (t = 24 s) | Neighbor $V_{\text{mem}}$ | Boundary `w` / `vgate` | Fuel Ledger Error |
| --- | --- | --- | --- | --- | --- | --- |
| `none` (`w = 0`) | 70 | `0.0586` | `-33.03 mV` | `-68.07 mV` | `0.000` / `1.000` | `0.0` |
| `uniform` (`w = 0.25`) | 68 | `0.4433` | `-55.12 mV` | `-66.30 mV` | `0.250` / `1.000` | `7.11e-15` |
| `plastic` (deficit-gradient `0.15 -> 1.0`) | 72 | `0.5691` | `-62.96 mV` | `-66.76 mV` | `0.520` / `1.000` | `7.11e-15` |
| `bio_gated` (`plastic` × Harris 1983, `gj_vthresh = 15 mV`) | 66 | `0.5659` | `-62.48 mV` | `-67.56 mV` | `0.447` / `1.000` | `7.11e-15` |

> **Correction (Codex review, PR #34).** The `bio_gated` row above was produced before a bug fix and should not be used. In `run_plastic_gj_betse_arm` the voltage-gate tracker was never installed, so the fuel transport saw a gate of 1 everywhere and `boundary_vgate` always reported 1.000; BETSE's own (quirky) gate still ran on the electrical side. The tracker is now installed in that arm too (`_install_clean_gj_gate`). This row, and any conclusion that voltage gating "does not seal off rescue" in live BETSE, need a rerun with BETSE 1.5 installed (`run_plastic_gj_betse_study()` in `betse_bridge.py`); the other rows are unaffected. Note also that the arms use different Voronoi meshes (66–72 cells), so between-arm differences carry that confound.

### 4. Wireless Ion-Channel Paracrine Relay (100% Gap-Junction Block)

All gap junctions are completely blocked (`junction = 0.0` in `bioelectric.py`; `sim.gj_block = 0.0` in BETSE 1.5). Depolarized lesion cells (`v > -45 mV`) secrete an extracellular messenger `m` that diffuses outside the cells and opens ligand-gated ion channels (`g_lig` in `bioelectric.py`; `sim.Dm_scheduled[iNa]` or `sim.Dm_scheduled[iK]` in BETSE 1.5):

| Arm | Engine | Lesion $V_{\text{mem}}$ | Neighbor $V_{\text{mem}}$ | Far $V_{\text{mem}}$ | Neighbor Shift vs. `gj_blocked_only` | Neighbor Messenger `m` |
| --- | --- | --- | --- | --- | --- | --- |
| `gj_blocked_only` | `bioelectric.py` | `-38.59 mV` | `-64.06 mV` | `-66.14 mV` | `0.00 mV` (baseline) | `0.000` |
| `gj_blocked_only` | Live BETSE 1.5 | `-33.04 mV` | `-68.21 mV` | `-68.26 mV` | `0.00 mV` (baseline) | `0.000` |
| `paracrine_excitatory` | `bioelectric.py` (`e_lig = 0 mV`) | `-17.35 mV` | `-31.19 mV` | `-32.48 mV` | `+29.74 mV` (propagating wave) | `1.652` |
| `paracrine_excitatory` | Live BETSE 1.5 (`Dm_scheduled[iNa]`) | `+42.64 mV` | `+33.77 mV` | `+33.77 mV` | `+101.98 mV` (propagating wave) | `1.778` |
| `paracrine_inhibitory` | `bioelectric.py` (`e_lig = -90 mV`) | `-55.17 mV` | `-66.93 mV` | `-66.75 mV` | `-2.42 mV` (hyperpolarizing) | `0.106` |
| `paracrine_inhibitory` | Live BETSE 1.5 (`Dm_scheduled[iK]`) | `-54.30 mV` | `-70.65 mV` | `-69.06 mV` | `-2.44 mV` (hyperpolarizing) | `0.108` |

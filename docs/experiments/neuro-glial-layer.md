# Coupled Neuro-Glial Organism: Spiking Neural Layer over Somatic/Glial Support

Modules: `src/proto_consciousness/neural_layer.py`, `src/proto_consciousness/bioelectric.py` (`BIO_SOMATIC`, `k_ext`, `step_k_ext`)  
Tests: `tests/test_neural_layer.py`, `tests/test_bioelectric.py`  
Results JSON: `docs/experiments/neuro-glial-results.json.gz`, `docs/experiments/wm-beta-gamma-glial-results.json.gz`

## Architecture

1. **Updated Somatic / Glial Layer (`BIO_SOMATIC` in `bioelectric.py`):**
   - Retains `BIO` defaults bit-identically while adding an opt-in extracellular potassium excess field (`k_ext`) and `step_k_ext()` for ATP-powered $K^+$ clearance plus spatial $K^+$ siphoning across open glial gap junctions (`d_k_gj`).
2. **Excitable Neuron-Like Layer (`NeuralLayer` in `neural_layer.py`):**
   - Fast voltage-gated Na⁺ activation (`e_na = +55 mV`) paired with a delayed-rectifier K⁺ recovery gate (`n_gate`, `tau_n_ms = 7.5 ms`) and ATP-powered Na/K pump (`pump_mv_ms`), producing self-resetting action potentials (`+25 mV` peak, `-79 mV` reset) instead of bistable latching.
   - Directed sparse E/I synaptic graph obeying Dale's law (80% AMPA-like excitatory `e_exc = 0 mV`, 20% GABA-like inhibitory `e_inh = -80 mV`) with optional Hebbian E→E plasticity (`hebbian_lr`), short-term activity-silent synaptic facilitation (`stp_gain`, `stp_tau_ms`), and Earl Miller–style top-down beta–gamma cross-frequency gating (`beta_hz`, `beta_amp`).
3. **Coupled Neuro-Glial Organism (`NeuroGlialOrganism`):**
   - 48 spiking neurons (38 E, 10 I) coupled 2-to-1 onto a 24-cell (`6 × 4`) somatic/glial bioelectric syncytium.
   - Spikes dump extracellular $K^+$ into the local glial cell (shifting neuronal $E_K$) and burn fuel; the glial syncytium siphons $K^+$ across plastic gap junctions and shuttles conserved lactate/fuel to active neurons (`max_ledger_error < 1e-11`).

## 1. Baseline Spiking & Glial Support Benchmark (Held-Out Seed `30000`, `1.0 s`)

| Arm | Mean / Lesion Firing | Spike Peak / Reset | Lesion Neural ATP | Lesion $K^+_{\text{ext}}$ | Final Glial Lesion $V_{\text{mem}}$ | Boundary Glial `w` | Max Ledger Error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `healthy_plastic_glia` | `50.7` / `46.0 Hz` | `+25.2` / `-79.2 mV` | `1.000` | `0.523` | `-59.20 mV` | `0.404` | `7.11e-15` |
| `disinhibited_no_gaba` | `111.8` / `105.2 Hz` | `+23.0` / `-75.7 mV` | `1.000` | `1.320` | `-49.64 mV` | `0.144` | `1.42e-14` |
| `knockout_blocked_glia` | `56.0` / `59.4 Hz` | `+25.2` / `-79.2 mV` | `0.501` | `0.769` | `-26.38 mV` | `0.000` | `7.11e-15` |
| `knockout_plastic_glia` | `51.4` / `48.4 Hz` | `+24.6` / `-79.2 mV` | `1.000` | `0.542` | `-57.55 mV` | `1.000` | `7.11e-15` |

## 2. Beta–Gamma Cross-Frequency Gating, Hebbian Working Memory & Focal Glial Failure (3 Held-Out Seeds `30000–30002`, Balanced 2AFC Cue-A / Cue-B)

Two competing 16-neuron Hebbian/STP assemblies (`A` over left glial columns, `B` over right glial columns) are tested on balanced Cue-A and Cue-B trials (`250 ms` cue, `750 ms` delay, `250 ms` nonspecific probe). True 2AFC discrimination `0.5 * (sel_cueA - sel_cueB)` rules out one-sided hyperexcitability confounds:

| Arm | 2AFC WM Discrimination | Cue-A / Cue-B Selectivity | Beta–Gamma PAC | Baseline Spiking | Assembly A ATP | Assembly A $K^+_{\text{ext}}$ |
| --- | --- | --- | --- | --- | --- | --- |
| `unmodulated_hebbian` | `0.507` | `+0.533` / `-0.482` | `1.00×` | `31.2 Hz` | `1.000` | `0.384` |
| `beta_gated_hebbian` (`16 Hz`) | `0.480` | `+0.307` / `-0.653` | `1.43×` | `21.8 Hz` | `1.000` | `0.245` |
| `focal_glial_failure_blocked` | **`0.187`** | `+0.572` / **`+0.197`** | `1.32×` | `29.2 Hz` | `0.200` | `0.592` |
| `focal_glial_failure_plastic_glia` | **`0.494`** | `+0.302` / `-0.686` | `1.69×` | `21.3 Hz` | `0.991` | `0.263` |

Key findings:
- **Beta–gamma gating saves energy while preserving working memory:** `16 Hz` top-down beta modulation phase-locks gamma bursts (`1.43×` permissive/suppressive ratio), cuts overall spiking by `30%` (`31.2 -> 21.8 Hz`), and cuts extracellular $K^+$ buildup by `36%` (`0.384 -> 0.245`) while preserving 2AFC discrimination (`0.480` vs. `0.507`).
- **Focal glial failure selectively breaks working memory before baseline spiking:** Blocking glial gap junctions during a 95% focal fuel knockout under Assembly A drops Assembly A's ATP to `0.200` and more than doubles its $K^+_{\text{ext}}$ (`0.245 -> 0.592`). Baseline spiking stays active (`29.2 Hz`), but hyperexcitable false-alarm intrusions from Assembly A flip Cue-B selectivity from `-0.653` to `+0.197`, collapsing 2AFC working-memory discrimination by `61%` (`0.480 -> 0.187`).
- **Plastic glia rescues working memory:** Turning on plastic glial gap junctions restores Assembly A's ATP (`0.991`), $K^+_{\text{ext}}$ (`0.263`), beta–gamma PAC (`1.69×`), and 2AFC working-memory discrimination (`0.494`) with exact fuel conservation (`max_ledger_error = 1.42e-14`).

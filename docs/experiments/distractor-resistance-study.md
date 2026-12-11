# Distractor Resistance in Working Memory: Miller Beta–Gamma Gating vs. Unmodulated Hebbian Assemblies and Glial Support

**Module:** `src/proto_consciousness/neural_layer.py` (`run_distractor_resistance_study`, `NEURAL_MILLER_HEBBIAN`, `NEURAL_HEBBIAN_UNMODULATED`)  
**Tests:** `tests/test_neural_layer.py::test_distractor_resistance_miller_vs_hebbian_and_glia`  
**Raw Results:** `docs/experiments/distractor-resistance-results.json.gz`  
**Evaluation Split:** Held-out seeds `30000, 30001, 30002` (balanced 2AFC: both Cue-A and Cue-B trials per seed, `6` trials per arm)

---

## 1. Motivation & Hypothesis

In Earl K. Miller's burst-coding framework (Lundqvist et al., *Neuron* 2016; Miller et al., 2018), working memory is maintained by a division of labor between **activity-silent short-term synaptic traces** (carrying item identity) and **top-down slow beta rhythms** (acting as an inhibitory executive gate over fast sensory gamma bursts).

This experiment tests three concrete, falsifiable questions on our coupled 48-neuron / 24-glia organism (`NeuroGlialOrganism`):
1. **Does top-down beta shielding protect a stored Hebbian/STP working memory from a mid-delay distractor better than an unmodulated Hebbian attractor?**
2. **Is a passive `16 Hz` beta oscillation enough by itself, or must top-down beta actively elevate its inhibitory hold during the distractor window?**
3. **If the underlying glial syncytium suffers a focal energy failure beneath one memory assembly, does the Miller beta shield still hold—or does potassium buildup / ATP starvation break distractor resistance while baseline spiking remains active, and can plastic glial gap junctions rescue it?**

---

## 2. Protocol (Balanced 2AFC Cue-A / Cue-B)

Each trial runs `1.25 s` (`50` windows × `25 ms`, neural integration step `dt = 0.2 ms`) on two competing 16-neuron Hebbian/STP excitatory assemblies (**Assembly A** over the left 2 glial columns; **Assembly B** over the right 2 glial columns) coupled through a shared 10-neuron GABAergic inhibitory pool:

1. **Cue (`0–250 ms`):** Excitatory pulse (`+4.2`) to the target assembly (`A` on Cue-A trials, `B` on Cue-B trials), priming its recurrent short-term facilitation trace (`stp_tau_ms = 700 ms`, `stp_gain = 2.40`) and Hebbian weights (`hebbian_lr = 0.015`).
2. **Early Delay (`250–500 ms`):** Cue off; baseline drive (`3.3`, noise `0.75`).
3. **Mid-Delay Distractor (`500–650 ms`):** Competing excitatory distractor (`+3.4`) injected into the **non-target** assembly (`B` on Cue-A trials, `A` on Cue-B trials).
   - In `miller_beta_shield_*` arms, top-down inhibitory beta hold surges (`beta_hold = 8.5`) during the `150 ms` distractor window.
   - In `oscillatory_beta_no_shield`, `16 Hz` beta continues oscillating with no shield surge (`beta_hold = 0.0`).
4. **Post-Distractor Delay & Readout (`650–1250 ms`):** Nonspecific probe (`+1.0`) to both A and B during `1000–1250 ms`.

**Primary metric:** Post-distractor 2AFC working-memory discrimination (`700–1250 ms`),
$$\text{WM}_{2\text{AFC}} = \frac{1}{2}\left(\text{sel}_{\text{Cue-A}} - \text{sel}_{\text{Cue-B}}\right), \qquad \text{sel} = \frac{r_A - r_B}{r_A + r_B},$$
which scores `+1.0` for perfect target retention, `0.0` at chance, and `< 0.0` if the distractor overwrites the memory. Using balanced Cue-A and Cue-B trials prevents one-sided hyperexcitability under Assembly A from masquerading as memory retention.

---

## 3. Results (5 Arms, Held-Out Seeds `30000–30002`)

| Arm | Post-Distractor 2AFC | Cue-A / Cue-B Selectivity | Distractor-Evoked Firing | Post Baseline Spiking | Assembly A ATP | Assembly A $K^+_{\text{ext}}$ | Max Fuel Ledger Error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `unmodulated_hebbian_distractor` | `0.266` | `+0.469` / `-0.063` | `39.9 Hz` | `35.4 Hz` | `1.000` | `0.554` | `7.11e-15` |
| `oscillatory_beta_no_shield` | **`-0.206`** | `-0.092` / `+0.320` | `48.2 Hz` | `34.7 Hz` | `1.000` | `0.461` | `1.42e-14` |
| `miller_beta_shield_distractor` | **`0.399`** | `+0.246` / `-0.553` | **`0.0 Hz`** | `25.4 Hz` | `1.000` | **`0.247`** | `1.42e-14` |
| `miller_distractor_blocked_glia` | **`0.112`** | `+0.386` / **`+0.162`** | `3.2 Hz` | `33.8 Hz` | `0.000` | `0.672` | `7.11e-15` |
| `miller_distractor_plastic_glia` | **`0.460`** | `+0.273` / `-0.647` | **`0.0 Hz`** | `24.4 Hz` | `1.000` | `0.263` | `1.42e-14` |

---

## 4. Key Findings & Interpretation

1. **Top-down beta shielding outperforms unmodulated Hebbian working memory:**
   - Without beta shielding (`unmodulated_hebbian_distractor`), the mid-delay distractor drives `39.9 Hz` of non-target firing and pulls post-distractor 2AFC discrimination down to `0.266` (Cue-B trials drop to `-0.063`).
   - With Miller's protective beta hold (`miller_beta_shield_distractor`), distractor-evoked firing drops to **`0.0 Hz`**, allowing the target's activity-silent STP trace to coast across the distractor and re-ignite cleanly (`2AFC = 0.399`, **`+0.133`** above unmodulated Hebbian) while cutting post-distractor spiking by **`28%`** (`25.4` vs. `35.4 Hz`) and cutting extracellular potassium buildup by **`55%`** (`0.247` vs. `0.554`).

2. **Passive oscillation alone is not a shield (important mechanistic control):**
   - In `oscillatory_beta_no_shield`, a `16 Hz` beta wave with no protective hold still opens its permissive half-cycle every `62.5 ms`. The distractor exploits that open window (`48.2 Hz`) and **overwrites** the stored trace (`2AFC = -0.206`). Effective distractor resistance requires active top-down gate closure during interference, not just background oscillation.

3. **Focal glial failure breaks distractor resistance even with the beta shield active—and plastic glia rescues it:**
   - Under a 95% focal glial fuel knockout beneath Assembly A with glial gap junctions blocked (`miller_distractor_blocked_glia`), Assembly A's ATP collapses to `0.000` and $K^+_{\text{ext}}$ surges to `0.672`. Even though baseline spiking remains vigorous (`33.8 Hz`), potassium-driven hyperexcitability leaks past the beta shield (`3.2 Hz` distractor firing; Cue-B selectivity flips from `-0.553` to `+0.162`), collapsing post-distractor 2AFC discrimination by **`72%`** (`0.399 -> 0.112`).
   - Enabling plastic glial gap junctions (`miller_distractor_plastic_glia`) siphons $K^+_{\text{ext}}$ back down (`0.672 -> 0.263`), shuttles conserved fuel from healthy glial territories (`max_ledger_error = 1.42e-14`), restores Assembly A's ATP (`1.000`), restores `0.0 Hz` distractor suppression, and recovers **`0.460`** post-distractor 2AFC discrimination.

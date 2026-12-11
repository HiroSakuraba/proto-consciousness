# Two model organisms on one cell model: neurons and non-neurons

Modules: `src/proto_consciousness/cell_model.py`, `src/proto_consciousness/two_organism_study.py`, `src/proto_consciousness/latent_probe.py`
Tests: `tests/test_two_organism.py`
Results: `docs/experiments/two-organism-results.json.gz` (rerun after the Codex fix that keeps gap-junction K⁺ out of the extracellular pool)
Seeds: calibration 0–3; evaluation 30000–30005 (6 organisms, 8 trials per arm each)

## The idea in one sentence

Every cell, neuron or not, is the same conductance model with the same list of ion-channel parts. A cell type is just how much of each part it makes. So "neuron" versus "non-neuron" is a position in one expression space, the brain-atlas types are other positions in that space, and differentiating a cell later means moving it there.

## Why this replaces the two-codebase design

The package this builds on (`neural_layer.py`, kept unchanged) ran spiking neurons on top of our planarian body-plan sheet used as "glia". That had five problems for the two-organism goal:

1. **Two codebases, not two cells.** Neurons and glia had nothing in common to differentiate along.
2. **The glia were the wrong cell.** The body-plan cell is bistable and carries polarity signals. An astrocyte sits flat near E_K, is mostly Kir4.1, and is coupled through Cx43.
3. **The Hebbian rule only counted spikes in the same 0.2 ms step, and only strengthened.**
4. **Energy ran about 1000× too fast.** Fuel was overwritten every 25 ms, and the pump was a fixed 4.5 mV/ms current, so "glial failure breaks memory" was partly built in.
5. **E_K was a linear shift with a floor at −25 mV.**

## Design

### One parts list

| Part | Gene(s) | What it does |
|---|---|---|
| nav | Scn1a/Scn2a/Scn8a | fast Na⁺ spike upstroke (Traub kinetics, Pospischil 2008) |
| kdr | Kcnb1 | delayed-rectifier K⁺ |
| kv3 | Kcnc1 | fast high-threshold K⁺: narrow spikes, fast firing |
| km | Kcnq2/3 | slow M current: adaptation |
| hcn | Hcn1 | sag |
| cav + sk | Cacna1c/a, Kcnn2 | Ca²⁺ entry and the afterhyperpolarization |
| kir2 / kir41 | Kcnj2 / Kcnj10 | strong (neuronal) and weak (glial) inward rectifiers; depend on [K⁺]o |
| k2p | Kcnk1/Kcnk2 | passive K⁺ leak |
| nalcn, clleak | Nalcn, Clcn2 | Na⁺ and Cl⁻ leaks |
| pump | Atp1a1/2/3 | Na/K-ATPase: 3 Na⁺ out, 2 K⁺ in, 1 ATP per cycle |
| eaat | Slc1a2 | glutamate uptake (3 Na⁺ in, 1 K⁺ out) |
| cx36 / cx43 | Gjd2 / Gja1 | neuronal / astroglial gap junctions |
| ampa, cpampa, nmda, gabaa | Gria, Grin, Gabra1 | receptors (NMDA has the Mg²⁺ block) |
| glycol, oxphos | Pfkfb3/Ldha, mitochondria | ATP from glucose and from lactate |

### The base cells

- **Neuron.** Nav, Kdr, a little Kv3, M current, HCN, Cav/SK and Kir2. A circuit needs both transmitters, so the neuron splits once: **neuron_E** (glutamatergic, the base profile) and **neuron_I** (GABAergic, more Kv3 and Kdr, no M current, Cx36, smaller and faster). Every further subclass is a later move.
- **Astrocyte.** Kir4.1 dominant plus some K2P, no Nav, EAAT2, Cx43, a strong pump, glycolytic, exports lactate. It is territory-sized, because one astrocyte covers a patch.
- **Progenitor (OPC-like).** High input resistance, small Nav and Kdr (it fails to fire a full spike), Ca²⁺-permeable AMPA receptors that receive synapses from local excitatory neurons, no gap junctions. It integrates an activity signal (Ca²⁺ through CP-AMPA) for a later fate decision.

### Physics that changed

- **Nernst reversal potentials** come from tracked [K⁺]i and [Na⁺]i in each cell and [K⁺]o in each patch.
- **ATP runs on seconds.** It is made from lactate and glucose, and spent by the pump in proportion to its actual current.
- **[K⁺]o is set by physics.** Spikes raise it; pumps, astrocytes, diffusion between patches and slow washout clear it.

### Hebbian learning

- **The rule:** minimal triplet STDP (Pfister & Gerstner 2006). A presynaptic spike depresses the synapse in proportion to the fast postsynaptic trace. A postsynaptic spike potentiates it in proportion to the presynaptic trace times the slow postsynaptic trace. The result behaves like BCM: synapses onto cells firing above roughly 8–10 Hz strengthen, below that they weaken, in proportion to presynaptic rate.
- **Bounds:** updates are additive, with hard bounds.
- **Homeostasis:** each cell has a synaptic budget (heterosynaptic competition), and the budget scales slowly toward a target rate.
- **Gating:** learning is on only while an item is presented (a third factor); scaling also runs between items.

### Short-term plasticity

E→E synapses use Tsodyks–Markram facilitation and depression, as in Mongillo et al. 2008's synaptic theory of working memory. The resting release probability is small (U = 0.03), so spontaneous firing doesn't saturate facilitation.

### Miller beta

- **The bursts:** brief 20 Hz beta bursts (3 cycles) arrive as top-down drive onto each patch's interneurons, patch by patch.
- **Global beta:** beta is high everywhere through the delay (the Lundqvist 2016 picture).
- **Spatial beta:** beta is held only over the columns not being remembered, from cue to probe (Lundqvist et al. 2023, "spatial computing").
- **The probe** has beta off everywhere, so the readout never uses the controller's knowledge.
- **Gamma is not imposed.** It would have to emerge from the E/I loop.

### Tissue and task

- **Layout:** a 4 × 2 sheet of patches. Each patch holds 16 neuron_E, 4 neuron_I, 1 astrocyte and 1 progenitor, with a shared [K⁺]o, glutamate and lactate. That makes 176 cells.
- **Items:** four, one per column.
- **Training:** each item is driven for 250 ms, 10 times, in shuffled order.
- **Trial:** cue (250 ms), delay with a distractor from another column (150 ms, mid-delay), then a non-specific probe. The cued item is decoded from the probe response.

### The latent-space probe

One probe is applied to three levels: late-delay neural population vectors, late-delay glial/extracellular state (astrocyte V, [K⁺]o, astrocyte Ca²⁺, glutamate, lactate and astrocyte ATP per patch), and cell-type space (log expression plus step-current features of 40 jittered cells per organism). It measures:

- **participation ratio:** the effective number of dimensions;
- **dim90:** components needed for 90% of the variance;
- **TWO-NN intrinsic dimension:** Facco et al. 2017;
- **decoding:** cross-validated decoding of the task label;
- **RSA stability:** how well condition geometry repeats across independent organisms.

A level "has a latent space" here if it is low-dimensional relative to its features, carries the task variable, and its geometry repeats across organisms.

## Results

### 1. Cell identity (step-current protocol vs literature ranges)

| Cell | Rest (mV) | Input resistance (MΩ) | AP half-width (ms) | Max rate (Hz) | Other | All targets |
|---|---:|---:|---:|---:|---|---|
| neuron_E | −69.1 | 93 | 1.03 | 46 | rheobase 80 pA, sag 0.19 | **pass** |
| neuron_I | −67.2 | 281 | 0.38 | 108 | no adaptation | **pass** |
| astrocyte | −96.6 (target ≥ −95) | 0.85 (target 1–30) | none | 0 | I–V ratio 1.32 (target 0.8–1.25) | **miss on 3** |
| progenitor | −93.3 | 704 | none | 0 | doesn't spike | **pass** |

The astrocyte is passive and silent as it should be, but it misses three targets:
- It sits right at E_K, 1.6 mV more negative than the range.
- Its territory-sized membrane puts input resistance just under 1 MΩ.
- Making Kir4.1 the dominant K⁺ path gave the I–V curve more rectification than the near-linear "passive" astrocyte.

Those three are the next calibration targets. In cell-type space the four types are separable from expression plus electrophysiology: 99.6% type decoding across organisms.

### 2. Hebbian assemblies

Within-item / between-item E→E weight rose from **4.60 to 6.77** (it rose in all 6 organisms: 4.57→7.26, 4.52→6.30, 4.78→7.64, 4.50→6.36, 4.50→7.39, 4.73→5.65). Mean E rate after training: 4.9 Hz.

### 3. Working memory with beta control (6 organisms, 48 trials per arm)

| Arm | Correct (chance 0.25) | Memory index | Distractor-evoked (Hz) | Max [K⁺]o (mM) | Astrocyte V (mV) |
|---|---:|---:|---:|---:|---:|
| no beta | 0.25 [0.12, 0.38] | 0.000 [−0.006, 0.006] | 20.2 [19.8, 20.5] | 5.83 | −88.3 |
| global beta | 0.29 [0.19, 0.44] | 0.002 [−0.002, 0.006] | 15.9 [15.3, 16.6] | 5.85 | −87.3 |
| spatial beta | 0.00 [0.00, 0.00] | −0.036 [−0.042, −0.030] | 15.9 [15.6, 16.3] | 5.86 | −87.3 |
| spatial + astrocyte Kir4.1 KO | 0.00 [0.00, 0.00] | −0.036 | 15.9 | 5.85 | −82.1 |
| spatial + astrocyte Cx43 KO | 0.00 [0.00, 0.00] | −0.036 | 15.9 | 5.86 | −87.3 |

- **Beta controls encoding.** Both beta arms cut distractor-evoked firing by about a fifth (20.2 → 15.9 Hz).
- **No working memory in any arm.** Without beta and with global beta, the probe readout is at chance.
- **Spatial beta makes it worse than chance.** The cued column is the only one released from beta. It keeps firing through the delay, adapts and depletes, and is the *quietest* column at the probe.
- **Glial knockouts do almost nothing here.** Knocking out Kir4.1 depolarizes the astrocytes by 5 mV but doesn't change [K⁺]o (−0.005 mM) or memory. Cx43 knockout raises peak [K⁺]o by only 0.003 mM. Over a 1.5-second trial the neuronal pumps dominate K⁺ clearance in this tissue, and with one astrocyte per patch [K⁺]o is nearly uniform, so Cx43 siphoning has nothing to move.
- **No gamma rhythm emerged.** The 30–80 Hz share of delay power is 0.25 in every arm, which is what irregular spiking gives with no rhythm at all ((80 − 30) / (200 − 4) ≈ 0.26).

### 4. Where is the latent space? (same probe at every level)

| Level | Features | Participation ratio | dim90 | TWO-NN | Late-delay item decoding (chance 0.25) | RSA across organisms |
|---|---:|---:|---:|---:|---:|---:|
| Neural population | 128 | 57.5 (45%) | 60 | 20.5 | 0.24 | 0.89 |
| Glial / extracellular state | 48 | 5.6 (12%) | 7 | 3.5 | **0.45** | 0.83 |
| Cell-type space | 36 | 2.5 (7%) | 5 | 7.1 | type 0.996 | 0.94 |

- **Neurons:** the task's phase geometry repeats across organisms (RSA 0.90), but late-delay activity is high-dimensional and carries nothing about the item.
- **Glia:** the glial and extracellular state is low-dimensional and **still holds the cued item when spiking doesn't** (0.45 against 0.25). Caveat: this is very likely a passive residue of the cue, mainly the slow astrocyte Ca²⁺ and the local [K⁺]o, glutamate and lactate in the cued column. It's a candidate latent store, not yet shown to be read or used.
- **Cell types:** cell-type space is the most compact and stable of the three, as expected from a parts list where types differ along a few coordinated axes.

## What failed, and why

- **Working memory.** The facilitation trace a cue leaves (on a calibration seed, u rose only from about 0.17 to 0.21) is small next to what spontaneous firing already builds up, and adaptation plus synaptic depression after delay activity outweigh it. Mongillo's mechanism needs a near-critical recurrent loop, which this small conductance network with strong local inhibition doesn't reach. Calibration explored stronger recurrence, and it tipped into runaway firing.
- **Gamma.** No E/I rhythm formed with 4 interneurons per patch and the current time constants.
- **Astrocyte electrophysiology:** three misses, listed above.
- **Glial manipulations:** the astrocyte's share of K⁺ clearance is too small to matter on this timescale.

## Next steps

1. **Get a working-memory regime first.** Search recurrence, inhibition and U on the calibration seeds, scoring persistent or reactivatable assembly activity. Then rerun the beta arms.
2. **Calibrate the astrocyte.** Fix the I–V linearity (the Kir4.1 / K2P split), rest within range, and a larger share of K⁺ uptake. The Kir4.1 knockout should then show impaired clearance, as in vivo.
3. **Replace qualitative expression with atlas data.** Load BICCN MOp trimmed-mean expression for the parts-list genes (a CSV from the Allen portal). Then place IT, ET, PV, SST, VIP, Lamp5, astrocyte, oligodendrocyte, OPC and microglia as anchors in the same space, and score distance to them.
4. **Test whether the glial trace is used.** Clamp astrocyte Ca²⁺ or [K⁺]o after the cue and see whether anything downstream changes.

## Sources

- Pospischil et al. 2008, Biol Cybern, minimal HH models for cortical neuron classes (Nav/Kdr/M kinetics).
- Pfister & Gerstner 2006, J Neurosci, triplet STDP.
- Mongillo, Barak & Tsodyks 2008, Science, synaptic theory of working memory.
- Lundqvist et al. 2016, Neuron, gamma and beta bursts in working memory; Lundqvist et al. 2023, Nat Commun 14:1429, "Working memory control dynamics follow principles of spatial computing".
- Facco et al. 2017, Sci Rep, TWO-NN intrinsic dimension.
- Scala et al. 2021, Nature 598:144, Patch-seq of mouse motor cortex (BICCN), the atlas target.
- Astrocyte passive conductance, Kir4.1 and K2P: Zhou et al. 2006 and Kafitz et al. 2008 (passive I–V, very negative VM); Seifert et al. 2009 (Kir4.1 dominant); Zhou et al. 2009 (TWIK-1/TREK-1).
- NG2 glia / OPCs: Káradóttir et al. 2008, Nat Neurosci (spiking and non-spiking OPCs); Ziskin et al. 2007, Nat Neurosci (AMPA synapses onto NG2 cells, very negative VM).
- Neuron ranges: cortical pyramidal vs fast-spiking PV slice recordings (e.g. Cereb Cortex 2016, 26:180, Table 1).

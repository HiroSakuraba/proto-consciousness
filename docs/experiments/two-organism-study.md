# Two model organisms on one cell model: neurons and non-neurons

Modules: `src/proto_consciousness/cell_model.py`, `src/proto_consciousness/two_organism_study.py`, `src/proto_consciousness/latent_probe.py`
Tests: `tests/test_two_organism.py`
Results: `docs/experiments/two-organism-results.json.gz`
Seeds: calibration 0–3 (all tuning, including the working-memory search); evaluation 30000–30005 (6 organisms, 8 trials per arm each)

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
- **Astrocyte.** Kir4.1 and K2P in balance (a near-linear passive I–V), a Na⁺ leak balanced by a strong pump (so it rests a few mV above E_K), no Nav, EAAT2, Cx43, glycolytic, exports lactate. Three per patch form a Cx43 syncytium (120 nS junctions, all-to-all within a patch and one-to-one with each neighbouring patch). The profile and the syncytium came from the Gemini package.
- **Progenitor (OPC-like).** High input resistance, small Nav and Kdr (it fails to fire a full spike), Ca²⁺-permeable AMPA receptors that receive synapses from local excitatory neurons, no gap junctions. It integrates an activity signal (Ca²⁺ through CP-AMPA) for a later fate decision.

### Physics that changed

- **Nernst reversal potentials** come from tracked [K⁺]i and [Na⁺]i in each cell and [K⁺]o in each patch.
- **ATP runs on seconds.** It is made from lactate and glucose, and spent by the pump in proportion to its actual current.
- **[K⁺]o is set by physics.** Spikes raise it; pumps, astrocytes, diffusion between patches and slow washout clear it. Astrocyte endfeet (Kir4.1 on the perivascular side) hand absorbed K⁺ on to the blood. Without that sink, sustained learning drove [K⁺]o from 3.4 to 40 mM and the tissue collapsed, like spreading depolarization. With it, [K⁺]o peaks at 7–10 mM, the physiological "ceiling" range.

### Hebbian learning

- **The rule:** minimal triplet STDP (Pfister & Gerstner 2006). A presynaptic spike depresses the synapse in proportion to the fast postsynaptic trace. A postsynaptic spike potentiates it in proportion to the presynaptic trace times the slow postsynaptic trace. The result behaves like BCM: synapses onto cells firing above roughly 8–10 Hz strengthen, below that they weaken, in proportion to presynaptic rate.
- **Bounds:** updates are additive, with hard bounds.
- **Homeostasis is a fixed synaptic budget per cell.** Each cell keeps the summed strength of its plastic inputs it was born with. Between items, the inputs are renormalized to that budget, so learning can move weight toward co-active partners but never raises a cell's total excitatory drive. A budget that drifted with firing rate let training feed on itself on some organisms.
- **Gating:** learning is on only while an item is presented (a third factor). Normalization runs in the 750 ms rests between items.

### Short-term plasticity

E→E synapses use Tsodyks–Markram facilitation and depression, as in Mongillo et al. 2008's synaptic theory of working memory: U = 0.021, τ_F = 1.5 s, τ_D = 0.2 s. With that small U, spontaneous firing doesn't saturate facilitation, so a cue leaves a trace.

### Miller beta

- **The bursts:** brief 20 Hz beta bursts (3 cycles) arrive as top-down drive onto each patch's interneurons, patch by patch.
- **Global beta:** beta is high everywhere through the delay (the Lundqvist 2016 picture).
- **Spatial beta:** beta is held only over the columns not being remembered, from cue to probe (Lundqvist et al. 2023, "spatial computing").
- **The probe** has beta off everywhere, so the readout never uses the controller's knowledge.
- **Gamma is not imposed.** It would have to emerge from the E/I loop.

### Tissue and task

- **Layout:** a 4 × 2 sheet of patches; the four columns wrap into a ring, so no column sits at an edge. Each patch holds 16 neuron_E, 4 neuron_I, 3 astrocytes and 1 progenitor, with a shared [K⁺]o, glutamate and lactate. That makes 192 cells.
- **Wiring:** random, then each excitatory cell's total E→E and I→E input is equalized at birth, so no column starts out more excitable than another.
- **Items:** four, one per column.
- **Training:** each item is driven for 250 ms, 6 times, in shuffled order, with 750 ms rests.
- **Trial:** cue (250 ms), delay with a distractor from another column (150 ms, mid-delay), then a non-specific probe (150 ms, beta off everywhere).
- **Memory readout (paired):** a column's probe response when it was cued, minus the same column's response when another column was cued. Pairing within a column removes each column's own excitability. The plain argmax "correct" score is also reported.

### Finding the working-memory regime (calibration seeds 0–3 only)

The first version had no working memory at all. The search went in four steps:

1. **Random search, 60 settings × seeds 0–1, with pre-wired assemblies.** This varied recurrent and inhibitory strength, drives, U, τ_F and the M current. Two settings remembered cleanly; one was activity-silent.
2. **Confirming with real training failed.** Homeostatic scaling during the stimuli had shrunk the learned weights about 5×. Turning it off made the strongest setting run away.
3. **A trained search (30 settings) showed why.** About half the runs ran away. Tracing one showed the cause: [K⁺]o had no ceiling. That led to the endfoot sink, the 750 ms rests and the fixed budget.
4. **With those three fixes, the round 1 winner works with real training on all four calibration seeds.** The extra probe response for the remembered item was 3.7–6.8 Hz, with no extra delay firing. Its settings became the defaults: W_EE 0.0203, W_IE 0.0535, W_EI 0.0168, W_max 0.035, background 0.189, cue 2.11, probe 0.78 µA/cm², M current 0.58 on neuron_E. The held-out seeds were run only after that.

The search scripts are in `tools/wm_search.py` and `tools/wm_confirm.py`. Every round's results, plus the chosen settings, are in `docs/experiments/wm-search/`. Each round ran under the physics of its time: rounds 1–3 predate the endfoot sink.

### The latent-space probe

One probe is applied to four levels. The first three use late-delay samples: 25 ms bins from 1,000 to 1,350 ms into the trial, after the distractor and before the probe.


- neural population firing (128 excitatory cells);
- synaptic state: each excitatory cell's current release efficacy u·x (128);
- glial/extracellular state: astrocyte V, [K⁺]o, astrocyte Ca²⁺, glutamate, lactate and astrocyte ATP per patch (48);
- cell-type space: log expression plus step-current features of 40 jittered cells per organism (36).

It measures:

- **participation ratio:** the effective number of dimensions;
- **dim90:** components needed for 90% of the variance;
- **TWO-NN intrinsic dimension:** Facco et al. 2017;
- **decoding:** cross-validated decoding of the task label;
- **RSA stability:** how well condition geometry repeats across independent organisms.

A level "has a latent space" here if it is low-dimensional relative to its features, carries the task variable, and its geometry repeats across organisms.

### Changes ported from the Gemini package (this revision)

- the astrocyte profile;
- three Cx43-coupled astrocytes per patch;
- ring columns;
- input equalization at birth;
- leave-one-organism-out decoding for the glial level.

The working-memory settings were **not** re-searched. Rechecked on the four calibration seeds, memory held at +2.5 to +4.1 Hz paired (75–100% correct), a bit weaker than the +3.7 to +6.8 Hz before. The held-out seeds were run after that check.

Not ported: a negative background drive (it makes the network silent by construction), a reset of all ions and synaptic state after training (it hides the slow-state hangover), near-continuous "beta" (90 bursts/s with a 35% floor, effectively tonic inhibition), and its learning settings, which let assembly strength vary from 7 to 85 across organisms.

## Results (6 held-out organisms)

### 1. Cell identity (step-current protocol vs literature ranges)

Each step is measured against the same cell given 0 pA at the same moment, so slow ion and ATP drift cancels. Without this, low-resistance cells like the astrocyte gave nonsense.

| Cell | Rest (mV) | Input resistance (MΩ) | AP half-width (ms) | Max rate (Hz) | Other | Verdict |
|---|---:|---:|---:|---:|---|---|
| neuron_E | −69.3 | 150 | 1.00 | 43 | rheobase 80 pA, sag 0.13 | **pass** |
| neuron_I | −67.2 | 379 (target 80–350) | 0.38 | 108 | no adaptation | **miss on input resistance** |
| astrocyte | −92.3 | 5.1 | none | 0 | linear I–V (ratio 1.00) | **pass** |
| progenitor | −93.3 | 705 | none | 0 | doesn't spike | **pass** |

One small miss is left: the fast interneuron is about 8% too small. In cell-type space, all four types (and neuron vs non-neuron) are perfectly separable: 100% decoding across organisms.

### 2. Hebbian assemblies

Within-item / between-item E→E weight rose from 4.19 to 5.19 on average: 4.05→4.11, 4.34→5.38, 4.16→5.25, 4.28→4.25, 3.94→7.02, 4.38→5.13. So it rose in 5 of 6 organisms and stayed flat in two (one just below its start). Learning is weaker than in the previous revision (4.54 → 7.07), most likely because equalizing inputs at birth removed the head start that the most strongly wired cells used to give each assembly. Mean E rate: 4.9 Hz.

### 3. Working memory and beta control (48 trials per arm)

| Arm | Memory, paired (Hz) | Correct (chance 0.25) | Distractor trace (Hz) | Distractor-evoked firing (Hz) | Peak [K⁺]o (mM) | Astrocyte V (mV) |
|---|---:|---:|---:|---:|---:|---:|
| no beta | **+2.8** [2.4, 3.1] | 0.44 [0.40, 0.48] | +4.8 | 47.1 | 7.09 | −84.4 |
| global beta | **+4.5** [4.0, 5.0] | 0.58 [0.46, 0.73] | +5.1 | 37.6 | 7.08 | −83.9 |
| spatial beta | **+1.8** [1.4, 2.3] | 0.29 [0.19, 0.40] | +5.0 | 37.9 | 7.08 | −83.9 |
| spatial + astrocyte Kir4.1 KO | +1.7 | 0.29 | +5.5 | 37.8 | 7.13 | −79.0 |
| spatial + astrocyte Cx43 KO | +2.2 | 0.33 | +5.5 | 37.8 | 7.20 | −84.0 |

Paired differences across organisms:

| Comparison | Memory difference (Hz) | Organisms in that direction | Peak [K⁺]o difference (mM) |
|---|---:|---|---:|
| global − none | +1.74 [1.44, 2.03] | 6 of 6 | −0.003 |
| spatial − none | −0.94 [−1.11, −0.78] | 6 of 6 | −0.004 |
| spatial − global | −2.68 [−2.89, −2.44] | 6 of 6 | −0.001 |
| Kir4.1 KO − spatial | −0.09 [−0.22, +0.05] | 3 of 6 | +0.045 [0.039, 0.049] |
| Cx43 KO − spatial | **+0.36** [0.09, 0.63] | 4 of 6 higher | **+0.122** [0.108, 0.139] |

What it shows:

- **The tissue holds an item without holding activity.** Late-delay firing carries nothing about the item (25% decoding, chance 25%), yet the probe brings the remembered assembly back. The memory lives in facilitated synapses on assemblies that Hebbian learning built.
- **Global beta improves memory** in every organism, and cuts distractor firing by a fifth (47 → 38 Hz).
- **Spatial beta, as built here, makes memory worse** in every organism. Releasing only the remembered column from beta lets it fire through the delay, which uses up its synaptic resources. Global beta quiets it too, and that protects the trace. So the Lundqvist 2023 prediction fails in this form. A version where beta is released over the target column only at encoding and readout is the obvious next test.
- **Beta doesn't erase the distractor.** It cuts distractor firing, but the distractor still leaves a trace (about +5 Hz) as large as or larger than the cued item's.
- **The astrocyte syncytium now does measurable K⁺ work.** Knocking out Cx43 raises peak [K⁺]o by 0.12 mM, and Kir4.1 by 0.05 mM, where the single-astrocyte version barely moved it. The Kir4.1 knockout also depolarizes the astrocytes by 5 mV.
- **But losing the syncytium doesn't hurt memory here; if anything it helps** (+0.36 Hz). The likely reason is that the extra K⁺ makes neurons more excitable, which raises the probe response, and the paired readout counts that as memory. This is the opposite of the Gemini package's claim that Cx43 knockout degrades memory. Its version reset all ions after training and scored with argmax, so the two results are not comparable. Whether glia *help* memory is still open.
- **Gamma is weak.** The 30–80 Hz share of delay power is 0.30–0.32, against about 0.26 for irregular spiking with no rhythm.

### 4. Where is the latent space? (same probe at every level)

| Level | Features | Participation ratio | dim90 | TWO-NN | Late-delay item decoding (chance 0.25) | Train on 5 organisms, test on the 6th | RSA across organisms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neural firing | 128 | 49.5 (39%) | 56 | 13.0 | 0.25 | (cells differ by organism) | 0.97 |
| **Synaptic state (u·x)** | 128 | **2.9 (2%)** | 3 | 2.8 | **0.82** | (cells differ by organism) | 0.73 |
| Glial / extracellular | 48 | 5.0 (10%) | 6.5 | 3.4 | 0.48 | **0.69** | 0.88 |
| Cell-type space | 36 | 2.4 (7%) | 4 | 7.3 | type 1.00 | type 1.00 | 0.94 |

- **The synaptic state passes all three tests for a latent space.** It is very low-dimensional (about 3 effective dimensions out of 128), it carries the remembered item (82% against 25%), and its geometry repeats across independent organisms.
- **The spiking population doesn't.** It is high-dimensional and doesn't carry the item in the delay. Its geometry of task phases (cue / delay / probe) does repeat across organisms (0.97).
- **Glia carry a second, slower copy, and it transfers between organisms.** A decoder trained on five organisms' glial state reads the item in the sixth at 69%, better than within one organism (48%, which has fewer training trials). That means the glial code is laid out the same way in every organism. It's most likely a passive residue of the cue (astrocyte Ca²⁺, local [K⁺]o, glutamate, lactate), and it's not yet shown to be read.

That's a concrete answer to "where does a latent space emerge" in this organism. It's not in spikes. It's in a slow, low-dimensional state the spikes leave behind (synaptic first, glial second), which the spikes can read back.

## What's still missing

- **Spatial computing.** The spatial-beta arm needs the encoding/readout-only release version described above.
- **Distractor rejection.** Beta reduces distractor *firing* but not its *trace*.
- **Gamma.** No clear E/I rhythm. The next step is probably PV-like interneuron numbers and time constants (more I cells per patch, faster GABA).
- **Cell targets.** One small miss: interneuron input resistance (8% high).
- **Does the glial syncytium help memory?** It now clears K⁺ measurably, but removing it slightly *raises* paired memory (probably through excitability). Separating excitability from memory needs a readout that controls for it, e.g. the probe response to an uncued item in the same trial.
- **Atlas.** Gene-level comparison is still qualitative. The next step is to load BICCN MOp trimmed-mean expression for the parts-list genes and place IT, ET, PV, SST, VIP, Lamp5, astrocyte, oligodendrocyte, OPC and microglia as anchors in the same space.
- **Is the glial trace used?** The test is to clamp astrocyte Ca²⁺ or [K⁺]o after the cue and see whether the probe readout changes.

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

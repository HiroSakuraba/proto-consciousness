# Experiment 2: does the organism's internal map keep its shape while its cells drift?

`src/proto_consciousness/drift_geometry_study.py` turns Sylte, Kilias, Bartos & Sauer, *Representational drift in hippocampal CA1 is geometrically preserved* (Nature Communications 17:12243, 2026), into an experiment on the organism. It follows section 3 of the design document (`three-experiment-designs.html`). Results come from `python -m proto_consciousness.drift_geometry_study --seeds 30`, with 30 seeds per arm. Raw output is in `drift-geometry-study-results.json.gz`, and the scored predictions are in `drift-geometry-study-predictions.json`.

## The idea

In the paper, CA1 place cells change their tuning over days, but the *shape* of the population's activity stays fixed. The drift is a rigid rotation plus a translation in state space. Undoing it restores decoding, and that kind of drift is the easiest for a noisy downstream reader to track. Here the organism gets an internal map of *where along its body a disturbance is*. The question is whether that map drifts the same way, and whether a reader that steers rescue fuel can keep up.

## The model

**Inputs from the organism.** The 512-cell sheet (`bioelectric_study`, plan `sheet512`) receives a graded 3-hour brownout centred at a position along the body. Fuel is cut by 98% at the centre, with a Gaussian profile of 3 columns. The sheet's voltage map (512 values) is the input.

- A library of 128 positions, 4 per column, is simulated once.
- There are 16 position bins of 2 columns, playing the role of the paper's track bins.
- Trial noise is 2 mV per cell.
- The "novel environment" family is a depolarizing current (40 mV/s, same profile) instead of a brownout.

**The map layer.** 200 non-negative rate units run a similarity-matching network.

- Feedforward weights are Hebbian: ΔW = η(y uᵀ − W).
- Lateral weights are anti-Hebbian: ΔM = (η/2)(y yᵀ − M), and include self-inhibition.
- A homeostatic threshold keeps each unit active on about 1 trial in 8.
- Responses are the steady state of τ dy/dt = W u − θ − M y with y ≥ 0.
- The map forms over 30 pretraining sessions at η = 0.02. Then 20 sessions follow, each with 40 plastic trials and then 160 frozen test trials (10 per bin).

**Arms.**

| Arm | What changes after pretraining | Calibration (seeds 0–3) |
|---|---|---|
| Coordinated | Learning continues at a slower rate η = 0.0036, plus synaptic noise σ = 0.003 | η chosen so the session-20 population-vector (PV) correlation is about 0.25 |
| Frozen | No learning; synaptic noise only | σ = 0.064, chosen to match coordinated's session-20 PV correlation |
| Scrambled | The paper's random-drift simulation: each unit's session-1 tuning curve takes an independent random walk in place-field position (0.85 bins per session) and amplitude | Step chosen to match coordinated's session-20 PV correlation |
| Stable | Nothing (ceiling) | — |
| Novel | Coordinated, but on the current-injection input family | — |

**Measurements.** These mirror the paper:

- PV correlation with session 1, and the fraction of units with tuning r ≥ 0.7.
- A Gaussian naive Bayes decoder trained on session 1.
- Geometry, normalised so 0 means within-session and 1 means a completely shuffled map. Three measures: edge angles, local-subspace angles, and persistence-diagram lifetimes (ripser, H0 and H1). Every comparison uses half-sessions, so all terms carry the same noise.
- Alignment: centre, scale and rotate onto session 1 inside a 6-component PCA subspace, then project back.
- Rotation, translation and scaling over sessions, and a fixed-effects regression of PV correlation on all three.
- Null-space versus potent-space drift.
- An online reader (normalised LMS) that aims a rescue pulse at the decoded bin and learns from ground truth on a fraction f of trials.
- The oracle rotation-versus-shear noise test.

## Results

| Arm | Active units | Session-20 PV correlation | Units still tuned (r ≥ 0.7) | Edge-angle dissimilarity | Homology dissimilarity | Decoder error, raw (bins) | Decoder error, aligned (s1 → s20) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coordinated | 181 | 0.25 | 57% | **0.04** | **0.07** | 1.25 (chance 5.3) | 0.53 → 0.48 |
| Frozen | 198 | 0.26 | 18% | 1.00 | 8.8 | 2.67 | 0.40 → 0.97 |
| Scrambled | 178 | 0.28 | 15% | 0.59 | 0.41 | 2.50 | 0.54 → 0.68 |
| Stable | 178 | 0.98 | 99% | −0.01 | 0.00 | 0.16 | 0.60 → 0.64 |
| Novel | 178 | 0.22 | 52% | 0.04 | 0.01 | 0.73 | 0.15 → 0.17 |

**How the drift breaks down (coordinated).** Measured at sessions 2, 8, 14 and 20:

- **Rotation:** 19°, 43°, 63°, 74°.
- **Translation:** 0.010, 0.029, 0.044, 0.051 per unit.
- **Scaling:** 1.02 to 1.05.

In the regression of PV correlation on all three, rotation is the strongest predictor (β = −0.15), then translation (−0.09); scaling is near zero (+0.02). Of the drift, 91% lies in the session-1 decoder's null space, and the similarity transform explains 93% of the remaining, decoder-relevant drift. The paper reports most drift in the null space and about 90% of the decoder-relevant part explained the same way.

**The reader.** Share of rescue delivered to the right place, averaged over sessions 11–20:

| Feedback fraction f | 0 | 0.02 | 0.05 | 0.10 | 0.25 |
|---|---:|---:|---:|---:|---:|
| Coordinated | 0.56 | 0.58 | 0.62 | 0.65 | 0.72 |
| Scrambled | 0.36 | 0.38 | 0.42 | 0.48 | 0.59 |
| Frozen | 0.20 | 0.22 | 0.22 | 0.24 | 0.26 |
| Stable (ceiling) | 0.95 | 0.94 | 0.94 | 0.94 | 0.94 |

**The oracle noise test** (stable arm, error in bins at noise 0, 0.25, 0.5, 0.75 and 1 × the activity standard deviation):

| Drift | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|
| Rotation | 0.06 | 2.32 | 4.09 | 4.60 | 4.91 |
| Shear 1.0 | 0.06 | 2.26 | 4.12 | 4.62 | 4.79 |

Across 200 random well-conditioned matrices, error rises with orthogonality deviation (slope 0.28 bins per unit of deviation, r = 0.27).

**Cell turnover in the bioelectric body plan** (section 3.7). Up to 5% of trunk cells per day were replaced for 30 days, either by a copy of a neighbour or by a naive cell. Under both rules the body kept a clean gradient (fidelity 0.9994, Spearman with tied columns given average ranks), stayed one-headed and regenerated one head. The fidelity is the same to many decimal places under every rule and rate: the trunk gradient is an attractor, and a day of relaxation after the last replacement erases the damage. So this tests whether turnover leaves a lasting mark, not how the body copes during turnover; a measurement taken before the day's relaxation would be the stronger test.

### Predictions

| # | Prediction | Observed | Verdict |
|---|---|---|---|
| P2.1 | Coordinated: session-20 PV < 0.4 and frozen decoder near chance, while edge-angle dissimilarity < 0.3 | PV 0.25 [0.25, 0.26]; edge 0.04 [0.01, 0.06]; but decoder error is 1.25 bins against chance 5.3 | **Fail** (decoder part) |
| P2.2 | Frozen and scrambled reach similar decorrelation but edge-angle dissimilarity > 0.6 | Frozen 1.00 [0.90, 1.13]; scrambled 0.59 [0.52, 0.66] | **Fail** (scrambled is just short) |
| P2.3 | Alignment restores decoding in coordinated (within 25% of session 1), not in frozen or scrambled | Aligned-error ratio: coordinated 0.99 [0.82, 1.20], frozen 2.5, scrambled 1.45 | **Pass** |
| P2.4 | Rotation and translation grow, scaling does not; rotation the strongest predictor | As predicted | **Pass** |
| P2.5 | Novel family unstable at first, then settles into its own geometry, distinct from the familiar one | Stable from the start (edge 0.04, same as familiar); settles (0.0–0.03); distinct (1.03) | **Fail** (the "unstable at first" part) |
| P2.6 | Oracle rotation beats shear under noise; error rises with orthogonality deviation | No rotation/shear difference; slope positive | **Fail** (rotation-vs-shear part) |
| P2.7 | The online reader stays within 10% of stable at a smaller f under coordinated drift than under frozen or scrambled | No arm gets within 10% at any f. Coordinated is best at every f. | **Fail** (as worded) |

## What this shows

- **The central result holds.** The map's cells change their tuning, but its internal geometry is preserved: edge angles, local subspaces and topology all stay near their within-session level. Drift is mostly rotation and translation with no scaling. A rigid alignment restores decoding for this drift and not for random drift of the same size. Drift that changes tuning without changing shape is what continued Hebbian/anti-Hebbian learning produces here. The proposed CA1 mechanism (Qin et al., 2023) gives exactly this.
- **The drift comes from learning, not from noise.** With learning on, adding or removing synaptic noise made no difference to the drift rate. The map keeps re-solving the same similarity-matching problem from new random samples and wanders among equally good solutions. Freezing learning and adding noise instead destroys the geometry.
- **Downstream, shape-preserving drift is the easiest to follow.** At every feedback rate, a reader tracking the coordinated map delivers more rescue to the right place than one tracking scrambled or frozen drift of the same PV decorrelation. But none of them get within 10% of a drift-free map with up to 25% feedback.
- **The bioelectric body plan is even more robust than predicted.** Replacing cells with naive ones was tolerated as well as replacing them with neighbour copies. The pattern is an attractor that re-imposes itself on new cells within hours. That is a stronger kind of "the code is in the relations" than the prediction assumed.

## Where it differs from the paper, and why

- **Our drift is mostly gain redistribution, not field relocation.** By session 20, 57% of units still have their session-1 tuning shape (r ≥ 0.7); in CA1, fewer than 3% do. PV correlation falls because units' amplitudes shift relative to each other. That's why the frozen decoder stays well above chance (P2.1). A network with stronger competition, or a more continuous input manifold, would probably move fields more.
- **The novel family starts with a ready-made geometry (P2.5).** The map was pretrained on brownouts. Current injection at the same positions produces inputs similar enough that the existing map already gives them a consistent shape. The paper's mice had no comparable prior map of the new track.
- **The oracle test was set too noisy (P2.6).** At 0.25 × activity SD, every transform already decodes near chance. Also, the shear acts in only one plane of a 200-dimensional space, so its inverse amplifies very little of the noise. The random-matrix regression does show the expected trend. A lower noise range and a full-rank shear would make this a fair test; that is left as a follow-up, not tuned after the fact.
- **The scrambled control lands at 0.59 against a 0.6 bar (P2.2).** Independent shifts of smooth place fields keep much of the local geometry (each field stays a bump). A control that also reassigns which units are active would separate more.

## Implementation choices not fixed in the design

- **Continuous positions and the homeostatic threshold.** Inputs are sampled from 8 positions per bin, not 1. With only 16 fixed inputs, the map used about 16 of its 200 units. The threshold was added because without it most units went silent for good. With both, about 180 of 200 units form place-field-like tuning about 1.5 bins wide.
- **Pretraining and learning rate.** 30 pretraining sessions rather than 10, and a slower learning rate after pretraining, calibrated to session-20 PV ≈ 0.25. At the pretraining rate the map decorrelated completely, and the frozen and scrambled controls could not be matched to it.
- **Noise calibration.** The frozen arm's noise and the scrambled arm's step are calibrated to the coordinated arm's decorrelation, as the design's comparison requires. With the same noise as the coordinated arm, the frozen map barely changes.
- **Test trials.** 10 per bin rather than 40 trials per session in total, so geometry can be computed on matched half-sessions.

## Reproduce

```bash
python -m proto_consciousness.drift_geometry_study --seeds 30     # about 45 minutes on one core
python -m pytest -q tests/test_drift_geometry_study.py
```

Persistent homology needs `ripser` (`pip install .[geometry]`). Without it, that measure is skipped and the others still run.

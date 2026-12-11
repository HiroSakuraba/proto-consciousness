# Experiment 3: an overnight pruning event that switches on caring for a dependent

`src/proto_consciousness/caregiving_onset_study.py` turns Jamieson et al., *Overnight circuit remodeling enables the onset of caregiving in juveniles* (Nature Neuroscience, 2026, doi 10.1038/s41593-026-02522-7), into an experiment on the organism. It follows section 4 of the design document (`three-experiment-designs.html`). Results are from `python -m proto_consciousness.caregiving_onset_study --seeds 30`, with 30 animals per arm. The raw output is in `caregiving-onset-study-results.json.gz`.

## The idea

The paper shows young mice start caring for pups overnight between P14 and P15. They don't learn it. Microglia prune the dense, immature inputs to the galanin neurons of the medial preoptic area (MPOA-Gal), and the surviving synapses mature. The question here: can the organism acquire a new behaviour, feeding a dependent compartment, through a timed, subtractive rewiring? And does it take a *programmed* tag on which inputs go, or would activity-based pruning do it?

## The model

**Hub.** 40 rate units stand in for the MPOA-Gal neurons. A **bystander hub** of 40 units with the same wiring stands in for the Gal-negative neurons.

**Inputs.** Each unit starts with about 60 synapses from 62 input channels, in these groups:

| Group | Channels | Share of synapses | Signal |
|---|---:|---:|---|
| Dependent distress | 8 | 12% | The dependent's fuel shortfall |
| Caregiver supply | 8 | 18% | The organism's supply pulses |
| Context ("hippocampal") | 6 | 25% | Circadian phase plus recent supply |
| Own tiles | 24 | 30% | The organism's own tiles |
| Noise | 16 | 15% | Independent noise |

**Synapses.** 90% start immature: they transmit at 0.2 × weight and fail 70% of the time. Mature synapses transmit fully and fail 10% of the time.

**Output.** The hub's output steers fuel to a 4-cell dependent compartment with no supply of its own. The amount is scaled by how much of the hub's input comes from the dependent ("targeting").

**Timeline.** One tick is one hour; P10 is tick 0, and runs go to P40. A ten-tick test with a starving dependent attached runs on a copy of the animal on P12–P20, P30 and P40.

**Remodeling rules.**

- **T (instructive tag, the paper's model).** At P14.0 a developmental program tags 80% of the caregiver, context and own-tile synapses, 90% of the noise synapses and 5% of the dependent synapses. Microglia turn phagocytic at P14.25 and remove each tagged synapse with probability 0.3 per tick until P15.5. At P14.75, untagged survivors that transmitted during the window mature, and their weight triples.
- **H (Hebbian).** At P14.0, tag the 70% of synapses whose input correlates least with their unit's activity over the previous 48 ticks. The same removal and maturation steps follow.
- **Q (quiet).** The repo's existing rule (`atlas_upgrade_study.MICROGLIA_PRUNE_TICKS = 4`). Any synapse silent for 4 consecutive ticks is pruned, continuously.

## Results

### Onset

| Arm | Rescue at P14 | Rescue at P15 | Onset (median day, animals reaching it) | P40 |
|---|---:|---:|---|---:|
| Normal (rule T) | 0.02 | 0.60 | P15, 30/30 | 0.59 |
| Chronic microglia ablation | 0.02 | 0.02 | never, 0/30 | 0.02 |
| Transient ablation (P13–P18) | 0.02 | 0.02 | P19, 30/30 | 0.61 |
| Adult ablation (from P30) | 0.02 | 0.60 | P15, 30/30 | 0.59 |
| Hub gain ×3 at P14 | **0.13** | 0.60 | P15, 30/30 | 0.59 |
| Hub silenced at P15 | 0.02 | **0.00** | P16, 30/30 | 0.59 |
| Dependent present from P10 (T) | 0.02 | 0.64 | P15, 30/30 | 0.63 |
| Rule H | 0.02 | 0.01 | never, 0/30 | 0.01 |
| Rule H, dependent present from P10 | 0.02 | 0.00 | never, 0/30 | 0.00 |
| Rule Q | 0.00 | 0.00 | never, 0/30 | 0.00 |
| Rule T, context tagged at 95% | 0.02 | 0.77 | P15, 30/30 | 0.76 |

"Rescue" is the fuel moved to the dependent per tick; it needs 0.88 to be fully fed. Onset is the first test day at which rescue reaches half the normal adult level.

### Rewiring (normal arm, P14 → P15)

| Measure | P14 | P15 | Paper |
|---|---:|---:|---|
| Inputs per hub unit (convergence) | 60.0 | 16.6 | about 60 → 16 (adult about 7) |
| Context ("hippocampal") share | 25.1% | 18.3% | 25% → 4.5% |
| Mature fraction | 0.10 | 0.92 | more mushroom spines, fewer filopodia |
| Selectivity (TSI, + = dependent) | −0.97 | +0.20 | caregiver-tuned → pup-tuned |
| Transmission events per tick (sPSC-frequency analogue) | 15.0 | 8.0 | frequency **rises** |
| Mean event size (amplitude analogue) | 0.019 | 0.052 | amplitude unchanged |
| Bystander convergence | 60 | 60 | Gal-negative neurons: no pruning |

With context tagged at 95%, the context share falls to 5.4% and selectivity rises to +0.49. That matches the paper.

### Predictions

| # | Prediction | Observed | Verdict |
|---|---|---|---|
| P3.1 | Rule T: near-zero rescue at P14, near adult at P15 (a step); TSI flips sign | Highest P14 rescue 0.07; lowest P15 rescue 0.42; P15 equals adult; TSI flips in 30/30 | **Pass** |
| P3.2 | Convergence about 60 → 15 and context share about 25% → 5%; event frequency rises while synapse count falls, size unchanged; bystander unchanged | Convergence 60 → 16.6 and bystander unchanged; but context share only 25% → 18%, event frequency falls (15.0 → 8.0), event size triples (0.019 → 0.052) | **Partial** |
| P3.3 | Chronic: no onset; transient: none at P15, onset after P18, adult normal; adult ablation: no effect; early activation: drive up, rescue not; silencing: no rescue | All as predicted. Early activation triples mean hub output at P14 (0.14 → 0.41) but raises rescue only to 0.13, 22% of adult. | **Pass** |
| P3.4 | Early exposure does not move onset under T, but does under H | Unmoved under T. Under H there is no onset with or without exposure, so the test cannot discriminate as designed. | **Half** |
| P3.5 | H keeps the hub caregiver-tuned; Q works against onset | H: TSI −0.99, context share rises to 49%. Q prunes the hub to about 2 inputs per unit, including all dependent inputs. | **Pass** |

## What this shows

- **A timed, programmed pruning reproduces the paper's whole set of phenotypes.** One rule gives the overnight step, the retuning, the input pruning, the cell-type specificity, and every ablation and activation result. That includes the asymmetry where transient loss delays onset while chronic loss abolishes it.
- **The behaviour comes from subtraction.** Raising hub gain ×3 before the window triples hub output (0.14 → 0.41) but adds almost no targeted rescue. What's missing at P14 is selectivity, not drive.
- **Activity-based pruning cannot do it.**
  - The Hebbian rule keeps whatever correlates with the hub's current activity, which before P15 is caregiver and context input. It entrenches the juvenile tuning.
  - The quiet-synapse rule prunes inputs that are silent until a dependent appears, which is exactly the inputs the behaviour needs. It strips the hub almost bare.
  - So in this model, the tags must carry information the activity doesn't yet contain. That fits the paper's transient P14 surge of Gas6, Ptprd and Sema4a/5a.

## Where it fails, and why

- **The design's own tag probabilities can't reach the paper's context share.** Tagging context at 80% leaves 18% after pruning. Reaching about 5% needs about 95%, which the sensitivity arm confirms. This was an inconsistency in the design, found before running and kept as written.
- **Synaptic drive.** The paper found input frequency *rises* while spines are lost. Here the frequency falls by half and event size triples. In the model, immature synapses still transmit 30% of the time, so losing 72% of them removes many real events. The paper's lost filopodia are typically *silent*. A model with immature synapses that almost never transmit would likely reproduce the frequency rise, but that would be a post-hoc change and is left for a follow-up.
- **The discriminating test (P3.4) needs a Hebbian rule that can produce onset at all.** This one can't, so exposure has nothing to shift.

## Implementation choices not fixed in the design

- **Maturation timing.** Survivors mature at P14.75 rather than at the end of the window. At P15.0 they would mature on the exact tick of the P15 test, and onset would read as P16. With removal at 0.3 per tick, about 98% of tagged synapses are gone by P14.75.
- **Caregiver supply** is a synthetic stream of supply pulses (rate 0.25 per tick), not the trilogy environment's vascular inlet. The organism's fuel is a simple ledger: it pays 48 cells' essential demand and whatever it gives away.
- **Rule Q has no maturation step**; it only prunes. Rules H and Q act on both hubs, since they don't depend on cell type. Rule T tags only the Gal hub.
- **Hub activity** is the mean output of the Gal hub over the test ticks. Baseline event counts and sizes come from three consecutive ticks of one copy of the animal, so each sample is an independent draw.
- **Selectivity** is measured with noise-free probes: dependent channels at 1, versus caregiver channels at 1 plus context at 0.7.

## Caveats

- **Rule T builds in which inputs go.** What the experiment shows is that this kind of program, plus microglia, reproduces the whole pattern of phenotypes, and that two activity-based alternatives do not. Where the program comes from is outside the model.
- The dependent compartment stands for a dependent, not a pup. The paper's aggression after chronic depletion has no counterpart here. Hormone independence isn't modelled.

## Reproduce

```bash
python -m proto_consciousness.caregiving_onset_study --seeds 30            # about 5 minutes
python -m pytest -q tests/test_caregiving_onset_study.py
```

The pass/fail verdicts above are also written, in the shared comparison format, to `caregiving-onset-study-predictions.json` (and under `"predictions"` in the CLI output).

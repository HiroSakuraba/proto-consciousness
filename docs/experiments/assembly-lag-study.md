# Assembly prediction and late state swaps

This experiment uses the four-column spiking tissue from [PR #39](https://github.com/HiroSakuraba/proto-consciousness/pull/39). It follows two questions raised by Rajpal et al., *Quantifying the Emergence of Population-Level Activity in Neuronal Systems* ([PRX Life, 2026](https://doi.org/10.1103/r2tq-9vms)). Does population activity improve predictions of the parts at different lags? Can a late, cue-specific state steer the response to a neutral probe?

## Trial design

The cells receive the parent simulator's conductance equations, synaptic updates and neutral probe. Tissue is trained for two rounds of four cues with plastic synapses before evaluation. The same pretrained tissue is copied for each challenge. Cue-dependent beta is enabled only during the 200–450 ms cue. The subsequent distractor at 750–900 ms and the neutral probe at 1350–1500 ms use the same schedule in all treatment arms. The two opposing cues in each swap pair share an identical distractor and trial noise. All four cues are used, with two distinct input-noise repeats apiece.

The delay intervention changes timing only on existing excitatory synapses between different columns. Their topology, weights, and release rule are shared. One arm delivers each release immediately, one after 4 ms, and one splits arrivals between 1 and 7 ms. The split is balanced per source up to one edge, with weights paired in sorted order. AMPA and NMDA contributions take the same routes. Release and short-term plasticity are computed at emission. Local excitation, inhibitory synapses and gap currents keep the normal dynamics.

The state intervention uses the instant-delivery arm. At 1250 ms a saved trial is cloned. A matched trial with a different cue supplies either presynaptic facilitation and depression (`stp_u` and `stp_x`), the spatial pattern of extracellular potassium, or both. Potassium transplantation retains the recipient's volume-weighted mean. A sham copies the trial's own state and must reproduce each spike count and recorded state exactly. A nearest-centroid decoder fitted to the development tissues checks carryover of the original cue at the exact pre-swap time. The scored probe window is 1350–1550 ms, including 50 ms after the probe. The readout uses the highest-firing column. Its continuous measure is the shift in donor-minus-original firing relative to the sham.

## Prediction and inference

Separate development seeds (40100–40103) set the assembly partition, the time-dependent stimulus template and every prediction coefficient. The partition uses spectral clustering of within-condition spike count differences on the 950–1350 ms quiet delay. Four assemblies are requested because the assay has four task items. The assignment itself is inferred from activity similarity. Independent evaluation seeds (40200–40207) provide the scores.

The time template is estimated separately at every bin for each cue, distractor and delay arm. A local autoregression uses the target assembly's count and its 5, 10 and 20 ms history. The population model adds the contemporaneous mean activity of the other assemblies. Two controls substitute either the corresponding remote activity from the other repeat of that exact condition or the strongest single remote assembly, selected by leave-one-network-out validation on the development cohort. Each model is evaluated on the same held-out targets at 5, 10, 20, 40, 80, 160 and 240 ms wherever the window permits a complete history and target. Scores are percent reductions in squared error relative to the local baseline. The comparison against the matched repeat subtracts the residual stimulus-locked contribution under this null. The late-delay window at 950–1350 ms is primary. The cue window at 225–450 ms is secondary.

Intervals resample whole networks, preserving all their paired trials and delay arms. The pointwise intervals are 95%. The lag-wise simultaneous screen uses a Bonferroni adjustment within each arm and phase. These are exploratory estimates from a small synthetic cohort. The prediction score operationalizes incremental forecasting and is distinct from Rajpal et al.'s information-theoretic estimator. The anatomical intercolumn delay intervention and the local state transplants are explicit causal manipulations.

## Reproduce

From the repository root with NumPy installed:

```sh
PYTHONPATH=src python -m proto_consciousness.assembly_lag_study assembly-traces
PYTHONPATH=src python -m proto_consciousness.assembly_lag_analysis \
    assembly-traces docs/experiments/assembly-lag-results.json
python -m pytest -q tests/test_assembly_lag_study.py tests/test_two_organism.py
```

Traces are reproducible bit for bit on one machine, but not across machines. Floating-point differences in the spiking dynamics grow during training.
- On this repository's code, the tissue for seed 40200 builds identically to the archived one: the same pre-training assembly strength, 4.2153.
- Rerunning that seed here gives the same pattern, though not the same spikes:
  - synaptic swap +5.1 Hz (archived +5.5);
  - both swaps +5.6 Hz (archived +5.7);
  - potassium swap +0.3 Hz (archived +1.7). The potassium effect is small and varies from seed to seed.

There is one `seed-*.npz` per network. `spikes` stores millisecond neural spike counts. `states` stores 5 ms samples of excitatory presynaptic facilitation, depression, patch-level potassium, glutamate, lactate and astrocyte calcium, in that order. The 5 ms state sample is taken at the end of each bin. `keys` columns are delay-arm index (instant, fixed, spread), noise repeat, cue and distractor. `columns` and `excitatory` describe the spike columns. `swap_keys` contains repeat, original cue, distractor, donor cue and intervention name. `swap_rows` contains original cue, donor cue, argmax readout, then the four probe firing rates in Hz.

## Held-out results

The [machine-readable results](assembly-lag-results.json) include all scores,
per-network effects and intervals. The full run produced 288 intact
trials and 384 sham or transplant continuations in 12 networks. The table
uses the eight evaluation networks, each with eight matched trials.
The development-trained decoder identified 60/64 cues from synaptic state
and 59/64 from potassium immediately before the swap (25% chance).

| Instant-delivery intervention | Original item chosen | Donor item chosen | Change in donor-minus-original firing, Hz (paired 95% interval) |
| --- | ---: | ---: | ---: |
| Sham | 28/64 | 1/64 | 0.00 |
| Synaptic state | 0/64 | 33/64 | +5.24 [4.85, 5.68] |
| Potassium pattern | 21/64 | 5/64 | +0.87 [0.63, 1.15] |
| Both | 0/64 | 37/64 | +5.97 [5.54, 6.41] |

When the synaptic trace was swapped, the original item stopped winning
and there were 32 new donor calls. The donor still lost in 31 of 64
trials, usually to a different competing column. Adding the potassium
pattern shifted the firing contrast another 0.73 Hz [0.52, 0.94].
The factorial interaction was −0.14 Hz [−0.55, 0.20]. These interventions
support causal steering by both state variables under this protocol,
with a larger behavioral effect from the synaptic trace. The synaptic
arm perturbs facilitation and depression together, so their individual
contributions remain open. The single pre-probe swap tests availability
for readout after the distractor and 100 ms before the probe. A timed series of swaps would be
needed to map how long the stored content remains usable.

### Incremental forecast skill in the quiet delay

Entries are percent error reduction relative to the local-history
predictor, with paired 95% intervals. The full results also include the
trial-matched null and the strongest single peer.

| Intercolumn transmission | 5 ms | 10 ms | 160 ms |
| --- | ---: | ---: | ---: |
| Instant | 0.53 [0.36, 0.71] | 0.34 [0.16, 0.50] | −0.01 [−0.10, 0.07] |
| Fixed 4 ms | 0.51 [0.38, 0.65] | 0.29 [0.11, 0.45] | −0.12 [−0.16, −0.08] |
| Mixed 1 and 7 ms | 0.62 [0.45, 0.81] | 0.32 [0.19, 0.45] | 0.01 [−0.04, 0.05] |

All three delay arms beat the trial-matched null at 5 and 10 ms under the
simultaneous lag screen. At 5 ms the population also beat the strongest
single peer in all three arms under pointwise intervals. At 160 ms,
the fixed and mixed arms beat the matched-repeat model, but their
population forecasts did not beat the local-history model. The repeat
control and local predictor therefore support different conclusions at
that lag. The eight evaluation networks provide no clear evidence that
adding delay heterogeneity extended the useful forecast horizon beyond
10 ms. Intact correct calls were 28/64, 26/64 and 25/64 for instant, fixed
and mixed delays respectively. The inferred groups contain a mixture
of anatomical columns, so the forecast conclusions are tied to this
functional partition and task protocol.

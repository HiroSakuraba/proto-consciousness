# Phase-sensitive transfer of reinstated patterns

A source tissue has already seen an item, waited through a distractor and
received the same nonspecific recall probe as in the
[joint timing study](joint-assembly-timing.md). This follow-up asks how much
of its resulting spatial firing pattern an independently initialized
neuro-glial tissue can reconstruct from one stream of spikes. The receive
stage uses the existing membrane, synapse and glial models.
[Phase-coding paper](https://doi.org/10.1073/pnas.2617434123)

## Protocol

- Take the source's observed excitatory spikes between 1350 and 1500 ms
  from the unshifted archive. Pool eight neurons per lane, with four lanes
  per anatomical column. Give the eight highest-activity lanes an early
  pulse and the other eight a late pulse. Break ties independently of the
  cue. This deliberately preserves relative activity rather than the
  source's fine spike timing.
- Use one stream with 16 distinct timestamps. A lane's pulse occurs at
  its position in a 16 ms phase cycle, in either an early or a late 32 ms
  window. The receiver assigns the pulse to a lane by its phase against
  a prescribed local reference. Each assigned lane delivers a fixed
  0.12 mS/cm² synaptic conductance increment to two excitatory neurons through
  the standard AMPA and NMDA arrival path. Native recurrence continues.
- Initialize each receiver independently, settle it for 60 ms and fork
  that checkpoint across arms and cues in the same seed and repeat.
  Neither receive tissue gets the original cue, distractor, probe, source
  state, or source's lane scores. The first receiver's early-minus-late
  spike counts are the entire input to the second encoder. The second
  hop uses a different tissue and an independent realization of the
  control.
- Test four arms. Align both references, shift both transmit and receive
  clocks by 5 ms, rotate the receiver clock alone by a seeded nonzero
  number of slots, or permute the receiver's phase-to-lane assignment.
  The two receiver-only controls use the exact aligned timestamps.
  Every arm sends eight early and eight late spikes in total, and each
  targeted neuron gets exactly one increment per hop. This matches input
  conductance, while leaving the receiver's spiking and metabolism free
  to respond.
- Score reconstruction against the source's 16 lane bits and against
  the immediately preceding sender. Score four-way cue identity and two
  binary routing rules from the recipient's spike counts. The binary
  rules group cues by half (0–1 vs. 2–3) or by parity (0, 2 vs. 1, 3).
  These are offline readouts of possible uses of the same pattern.
  Nearest-centroid readouts are fitted to aligned development receivers
  and frozen across arms. A separate source readout is fitted to the
  encoded source bits. No readout drives the tissue or repairs the stream.
- Use four development networks (40100–40103) and eight held-out networks
  (40200–40207). Each contributes two repeats of each of four cues with
  paired receiver checkpoints and control assignments. The 95% percentile
  intervals resample networks, the independent units. The primary
  comparison is aligned versus phase-shuffled reconstruction. Cue chance
  is 25%, and a random balanced lane pattern agrees on 50% of bits on
  average. Intervals are descriptive and pointwise.

## Held-out results

| Phase condition | Source bits, hop 1 | Source bits, hop 2 | Cue, hop 1 | Cue, hop 2 |
| --- | ---: | ---: | ---: | ---: |
| Aligned | 88.9% | 81.3% | 34/64 | 28/64 |
| Both clocks shifted | 87.1% | 78.7% | 32/64 | 27/64 |
| Receiver clock shifted | 47.5% | 48.0% | 18/64 | 16/64 |
| Receiver phase slots shuffled | 51.6% | 48.4% | 14/64 | 11/64 |

The aligned arm beat the phase shuffle by 37.3 percentage points on the
first hop (paired 95% interval 32.8 to 41.6) and 32.8 points on the
second (29.3 to 36.1). The corresponding losses from shifting both clocks
were 1.8 points (−1.2 to 4.9) and 2.5 points (−0.4 to 5.5). Mean
recipient spike counts were similar across arms, ranging from 22.4 to 22.7
on the first hop and from 22.1 to 22.2 on the second (rounded).

The source code identified the original cue in 36 of 64 held-out trials.
After the second aligned hop, the two binary readouts scored 40/64 for
region (95% interval 50.0–75.0%) and 47/64 for alternate route (64.1–84.4%).
The shuffled receivers scored 25/64 and 30/64 on those readouts.

### Exploratory extension to six hops

After seeing the two-hop results, we extended the same runs to six distinct
receivers with the same settings. The extension reproduced every two-hop
trial exactly. Hops three through six reuse the same seed cohort.

| Hop | Source bits, aligned | Source bits, shuffled | Cue, aligned | Cue, shuffled |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 74.0% | 48.8% | 28/64 | 19/64 |
| 4 | 68.8% | 51.2% | 27/64 | 21/64 |
| 5 | 65.2% | 47.7% | 26/64 | 13/64 |
| 6 | 62.9% | 50.8% | 25/64 | 13/64 |

At hop six, the mean aligned receiver copied 88.1% of its immediate
sender's bits, while its agreement with the original source was 62.9%.
The aligned advantage over shuffled end-to-end copying was 12.1 points
(paired 95% interval 6.3 to 18.9). The alternate-route advantage at this
hop was 12.5 points (−4.7 to 28.1), so its longer-range advantage is less
clear than the pattern fidelity result.
[Numerical results](phase-handoff-results.json)

## Reproduction

Use the original timing trace archive when available. To regenerate it
and run the handoff from the repository root:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m proto_consciousness.assembly_timing_study timing-traces
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m proto_consciousness.phase_handoff_study timing-traces handoff.json
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m proto_consciousness.phase_handoff_study timing-traces handoff6.json --hops 6
```

The output includes per-trial patterns, readout scores and spike counts
as well as the network-level summary. The calibration run can be isolated
with `--seeds 40100 40101 40102 40103`.

## Interpretation

The encoder and phase stencils are specified by the experiment. A positive
result establishes that the modeled tissue can reconstruct useful content
with this channel and that the relative phase map contributes to the
transfer. A receiver can reconstruct its source pattern accurately even
when the source reinstated the wrong item. This assay observes spikes during
delivery. Longer retention, flexible action in the receiving tissue, and
self-maintained reference alignment require separate tests.

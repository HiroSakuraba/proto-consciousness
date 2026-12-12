# Joint assembly forecasts and timing replay

This follow-up starts from the tissue and recording protocol in
[the assembly lag study](assembly-lag-study.md). It tests whether keeping
each assembly's identity improves forecasts of a future combination
of active groups. A separate replay experiment perturbs the timing of
excitatory traffic between anatomical columns during the quiet delay.

## Forecasts

Four development networks (40100–40103) determine the assignment of
neurons to four assemblies. This repeats the spectral clustering of
within-condition spike residuals from the earlier assay. A group is active
in a 5 ms bin if its spike count per neuron exceeds its median in the
development quiet delay. A 4-bit target records all four groups. The
development activity template is specific to the cue, distractor and time
bin. It provides the same stimulus context to all forecasts.

The joint forecast adds each group's deviation from the pooled activity
at 0, 5, 10 and 20 ms of history. It competes with a pooled forecast, a
forecast that also receives the strongest single group's deviations, and
a control in which the individual deviations come from the matching
repeat of the same cue, distractor and time. The last control retains the
actual pooled history and the joint model's feature count. The strongest
single group is selected by leave-one-development-network-out validation
separately for each phase and forecast lag.

The primary window is the quiet delay, 950–1350 ms. The cue window,
225–450 ms, is secondary. Lags are 5, 10, 20, 40, 80, 160 and 240 ms where
the window can contain the full history and target. Scores are held-out
log loss in bits per forecast. The primary score assigns probability to
*which groups* are active at the observed number of active groups. It
corresponds to the ordinary joint log loss minus the log loss for that
number. This checks spatial composition while scoring the forecast after
the future count is known. The JSON also records full joint and count
scores. Whole-network bootstrap intervals preserve all within-seed
pairings. The composition screen adjusts intervals across lags and
the three named comparators within each phase. As a sensitivity check
after inspecting the earlier archive, each identity model's logits are
shrunk toward the pooled model. The mixing weight is chosen by leaving
out one development network at a time and scoring composition, with
possible weights 0, 0.125, 0.25, 0.5 and 1. The eight held-out networks
never choose these weights.

The previous instant-delivery archive is analyzed as a sensitivity check.
It contains the same seed IDs. The fresh simulations on the merged code
supply the primary forecasts and the timing intervention.

## Timing intervention

Each network trains for two rounds, then sees four cues and two repeats.
Spatial beta ends at cue offset. The four timing arms fork from the
same state at 950 ms, 50 ms after the distractor ends. For the next
400 ms, the instrument moves the selected cross-column E→E pathway to
a one-integration-step delivery bank (0.05 ms). The bank measures
presynaptic release events from the live fork. The unshifted replay
reads that exact bank and must reproduce the live spike trace. The
other forks replay either a common time offset for all four source
columns, or separate offsets drawn by permuting 0, 5, 10 and 15 ms
within a trial. The common offset is the first element of the same
permutation. It can be zero in a given trial. Circular shifts happen
within 50 ms blocks, so every source and recipient pair retains its
integrated excitatory input in each block. These are open-loop
replays during the intervention window, with all transmission restored
to the usual live rules for the neutral probe.

The manipulated inputs are grouped by anatomical source column. The
forecast analysis uses the separate activity-derived partition.
The primary behavioral contrast is relative shift minus common shift
in the cue column's probe firing advantage over the two neutral
columns. The report also includes four-way recall, distractor firing,
mean 5 ms intercolumn firing correlation, and the changes in realized
firing rates. The rate checks use practical margins of ±5% for pooled
excitatory and inhibitory firing and ±10% for each anatomical column
during the quiet delay. Timing is separated from gross rate effects
only to the resolution of those checks. The perturbation acts on
signal arrival times, so it does not independently identify one
specific oscillator or representational feature.

## Run

```sh
PYTHONPATH=src python -m proto_consciousness.assembly_timing_study assembly-timing-traces
PYTHONPATH=src python -m proto_consciousness.joint_assembly_analysis \
    assembly-timing-traces docs/experiments/joint-assembly-timing-results.json
PYTHONPATH=src python -m proto_consciousness.joint_assembly_analysis \
    assembly-lag-traces archived-prediction.json --archived-prediction
python -m pytest -q tests/test_joint_assembly_timing.py tests/test_assembly_lag_study.py
```

The trial archive stores one NPZ per seed. `spikes` is trial by
millisecond by neuron on the live path. `keys` maps each trial to arm
index zero, repeat, cue and distractor. `intervention` is trial by
timing condition by millisecond by neuron on held-out seeds. The
intervention time axis starts at 950 ms and ends at 1550 ms.
`conditions` names the timing axis. The `columns` and `excitatory` arrays
describe neural identities. `max_input_error` records the largest
absolute dose discrepancy across pairs, blocks and trials.

## Results

The fresh simulations used merged `main` at `69f4468`. All 96 intact
spike histories through 950 ms matched their older instant-delivery
counterparts exactly. The quiet-delay segment was simulated afresh
with the one-step capture and replay bank. The [results JSON](joint-assembly-timing-results.json)
includes scores, intervals, per-network values and the group assignments.

### Prediction of joint activity

At 5 ms during the cue, the primary identity model improved composition
log loss by 51 millibits per forecast over its stimulus-matched repeat
control (adjusted interval 31 to 74). Its gap over the pooled forecast
was 2 millibits (−6 to 9), and the strongest single-group forecast had
the better mean. In a sensitivity analysis that shrank identity
forecasts toward the pooled model, the joint forecast gained 14.4
millibits at 5 ms versus pooling (pointwise interval 11.7 to 16.9) and
6.0 millibits versus the strongest single group (4.2 to 8.0).
The archived instant trajectories gave a 5 ms sensitivity gain of
8.5 millibits versus pooling, using the same eight seed IDs.

In the primary quiet-delay analysis, the pooled model had lower
composition loss than the full identity model at every tested lag
from 5 to 240 ms. A few lags beat the repeat control, including
240 ms, while performing worse than pooling and the single-group
model. When the development data could shrink the identity component,
they set it to zero at 20–240 ms. At 5 ms the resulting gain over
pooling was 2.1 millibits (pointwise interval −0.1 to 4.3). This assay
supports a brief cue-time contribution from assembly identity.
Evidence that identity extends the useful forecasting horizon into
the quiet delay remains unresolved.

### Causal timing replay

| Timing condition | Correct recall | Cue firing advantage | Trials with changed quiet spiking |
| --- | ---: | ---: | ---: |
| Unshifted replay | 28/64 | 2.074 Hz | 0/64 |
| Common shift | 24/64 | 1.991 Hz | 44/64 |
| Relative shift | 29/64 | 1.992 Hz | 64/64 |

The unshifted replay matched every live spike trace. The largest
discrepancy in delivered input per recipient, source and 50 ms block
was 6.94 × 10⁻¹⁸ in model conductance units. Relative shifting decreased
the mean pairwise 5 ms column spike-count correlation by 0.0077
versus unshifted replay (paired 95% interval −0.0153 to −0.0002).
The relative shift's pooled excitatory and inhibitory rate intervals
were inside the ±5% margin, and the individual column intervals were
inside ±10%.

The primary effect, relative minus common shift, was +0.001 Hz in cue
advantage (−0.197 to +0.195). Relative shift versus unshifted replay
changed correct recall by +1.6 percentage points (−6.3 to +9.4).
Changing the detailed timing during this window changed the spiking
trajectory with little evidence of loss in the measured readout.
The intervention only applies to cross-column E→E events during
the quiet delay. The cue-time predictive finding concerns a different
window, where timing was unperturbed in the causal test.

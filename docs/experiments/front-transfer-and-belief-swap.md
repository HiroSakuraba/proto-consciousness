# Moving-front transfer and shared-belief intervention

These are the fourth and fifth internal-model checks. They use the same
2,056-cell sheet simulator as the earlier validation. To reproduce the run:

```bash
PYTHONPATH=src python -m proto_consciousness.front_transfer_study \
  --development 12 --seeds 24 --start 400 --swap-seeds 16 --jobs 8
```

## Moving-front holdout

An artificial supply disturbance moves across the body. Six stations can
observe their available local inlet and send their first low reading with a
timestamp. The target does not tell either model when it is hit. Every
packet uses the vesicle channel's launch affordability, costs, cooldown,
arrival timing and receive cost. A loss-free control disables only random
encounter loss, keeping the other constraints. The two forecast models use
exactly the same receipt log in each trial.

A fixed-lag lookup estimates a typical time per vertical spacing on 12
development worlds. It does not fit lateral motion. The other model uses a
small, fixed grid over phase-front arrival at a reference point, horizontal
slope and vertical slope. It updates from delivered station events and
projects an arrival-time distribution onto a queried location. The sampled
hypothesis grid includes approach and retreat. The plane model is
conditional on a front having generated the evidence. It has no explicit
null or more complicated field model. Both models withhold a forecast until
at least two different stations report.

The holdout changes the speed, the heading, the station and target layout,
and the local contact geometry. The lesion arm cuts a strip of contacts and
kills one reporting station. Two challenge families give station events
without an approaching target event. In the sham family, two stations have
a transient inlet drop. In the retreat family, a front travels away from
the targets. All families are paired by scenario seed across transport and
model arms.

The scorer compares predictions already made six ticks before each of two
targets would be hit. The predictor does not see this scoring clock. It
also checks which of the two targets is forecast to be hit first when
their true arrival ticks differ. Absolute error of the posterior median ETA is averaged only for
available forecasts and reported with their denominator and interval width.
An operating policy can issue an alert when at least 65% of its arrival
distribution falls within the next ten ticks. Its first alert is useful
when it precedes the real hit by one through ten ticks. Later revisions
therefore cannot erase an earlier false or mistimed alert.

## Belief swap during a sensory blank

Early and late fronts are simulated separately with the same body geometry
and random seed. They produce tagged station histories and independently
inferred beliefs. At tick 31, stop feeding packets to the forecaster.
Continue the moving supply field, tissue dynamics, and physical message settlement. Clone each
recipient's body into four arms. Retain its forecast, copy it back as a
sham, transplant the other world's forecast, or erase the forecast.

One consumer schedules paid physical preparation at the recipient.
A separate diagnostic query at tick 33 asks the frozen state for the
arrival time and probability of arrival by a deadline at a new location
drawn after the blank begins. That location was not a sensor or a scoring
target during inference. A sensor read and a paid local hop are
independent controls. Swaps are evaluated in both directions. The test
reports all attempted seeds, any pairs lacking at least two observations per world and 4 ticks
of separation between the two inferred ETAs, and preparation cases that lose or regain an actionable time.

This assay demonstrates causal use of an explicitly shared representation
if both consumers track its content under swap. It does not establish
spontaneous construction of a workspace or subjective experience. The
transfer assay is on synthetic affine fronts. It does not establish
transfer to curved, merging, or unexplained disturbances.

## Results

Each transport arm used 24 scenario seeds for each of four approaching
front families, plus 24 sham and 24 retreat trials. At the six-tick
scoring lead, both forecasters had the same evidence and therefore issued
forecasts for the same target cases.

| Channel | Target forecasts available | Mean absolute ETA error, lookup / plane | Useful alerts on approaches, lookup / plane | Alerts on sham or retreat, lookup / plane |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 64/192 | 5.50 / 2.47 ticks | 37/96 / 30/96 | 26/48 / 0/48 |
| Encounter loss disabled | 156/192 | 4.24 / 0.55 ticks | 54/96 / 88/96 | 48/48 / 0/48 |

The plane also predicted the correct earlier target in 26 of 27
scoreable ordinary cases and all 72 loss-free cases. The vertically
aligned lookup assigned the same ETA to both targets. Its alerts were
often too early or late even when a front was approaching. Under ordinary
transport the plane's 80% intervals averaged 21.25 ticks in width,
versus 4.97 for the lookup. They covered every observed hit where the
plane issued a forecast, which points to conservative uncertainty in
this cohort. The drop in useful alerts under ordinary delivery matters
even with the improvement in ETA. Receipt availability and the cost of
missing a deadline remain part of the decision problem.

All 16 swap pairs had distinct forecasts, giving 32 recipient forks.
The later query followed the transplanted forecast in all 32. In the
24 forks where the original and transplanted states both scheduled
preparation, the timing followed the donor every time and shifted by
10 ticks on average. In the other eight, one state scheduled
preparation and the other did not. Sham writes matched the original
trials and erasure removed both forecast-driven responses in all 32.
Local inlet reads and the paid hop control were preserved.

[Compressed trial data](front-transfer-2056.json.gz)

## Options for the internal model

1. **A balance-sheet observer with a compact spatial forecast.** Record inlet,
   commanded work, and paid gifts separately instead of asking reserve slope
   to stand in for all three. Keep a small probabilistic front state for
   direction, speed, severity, and arrival time. Add explicit alternatives
   for an outside supply restriction, a self-induced drain, a local
   transient, and a retreat. Treat silence as missing unless transport
   behavior supplies evidence that the sender or path failed.
2. **A planner that prices the deadline.** Predict whether a new report will
   arrive in time to change a decision. Compare its expected work saved
   after launch, reception, and preparation costs with a conservative local
   response. Try early low-cost sensor pushes or a nearby independent
   measurement before adding a larger latent model. Score false
   preparation and missed protection jointly at matched energy.
3. **A learned correction for fronts the explicit model cannot express.**
   Keep the physical balance constraints and fit a small recurrent or graph
   model only to unexplained changes. Compare against the explicit observer
   on curved or merging fronts, correlated sensor failures, and moved body
   layouts. Require stronger held-out calibration and net service before
   adopting the added complexity.
4. **A reusable forecast record.** Put the posterior, timestamps,
   provenance, and expiry in one record available to action and delayed
   queries. The controlled swap supports that interface. Establishing
   flexible access beyond it requires independent consumers that can reuse
   the state under novel rules and causal tests of how the body constructs,
   updates, and reinstates the state.

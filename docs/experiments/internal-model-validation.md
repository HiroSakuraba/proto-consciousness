# Internal model validation

This study checks whether the tissue can predict what a probe will reveal,
whether the reading reaches the body by its decision deadline, and whether
a correct belief can change the amount of work the body saves.

## Paired worlds

Every scenario seed starts with one physical history and one random input
schedule. At tick 9, fork the same tissue state into external shortage,
internal draw, both, and sham worlds. In each world, replay waiting, pausing
optional work, and sending a remote probe. A pause costs energy and foregoes
optional work. The same simulated body advances under each action, including
normal metabolic and gift dynamics. Models see the same noisy reserve cue
before the fork and can update from the short-window reserve trend and a
timely remote reading. The hidden cause is available only for model fitting
on development seeds, scoring, and the cause-informed control.

At tick 33, fork each outcome again into doing nothing, preparing reserves,
curtailing optional work, and combining the two. Evaluate essential work
through tick 44. Preparation is deliberately offered as a direct paid
intervention so the old forecast gate cannot decide which responses are
available. It still uses the ordinary prepared physiology and requires real
reserves. Net service utility is delivered essential work minus diagnostic
and response energy and 0.15 times deferred optional work. Essential service
and costs are also reported separately. The fixed policy chooses its response
on development worlds. The cause-informed control also chooses on development
worlds, using the true cause but without future noise or extra resources.

## Measurement and delivery

The delivery control removes random encounter loss. It leaves the existing
request and reply times, affordability, uptake costs, and expiry rules in
place. Timely readings shared by the two arms must match in both content and
arrival tick. Late readings are logged and still incur cost, but cannot alter
the decision. One request ID can supply at most one usable reading.

The lookup and factored models train on the same samples per transport arm.
The factored model estimates local trend, remote reading, and delivery
separately. Its trial-level delivery estimate deliberately does not infer a
fault from silence. That choice is suitable for this test of unreliable
delivery. It can miss real coupling between a fault and a cell's ability to
pay for a packet. Forecasts are compared on identical held-out action forks
using log loss for the next observation and Brier score for the cause. Policy
utility differences are paired by seed, resampling every fork from a seed
together.

## Run the study

```bash
PYTHONPATH=src python -m proto_consciousness.internal_model_study \
  --size 128 --development 16 --seeds 24 --start-seed 280 --jobs 4
PYTHONPATH=src python -m proto_consciousness.internal_model_study \
  --size 128 --development 16 --seeds 24 --start-seed 280 --jobs 4 --extra-work 0
PYTHONPATH=src python -m proto_consciousness.internal_model_study \
  --size 2056 --development 16 --seeds 16 --start-seed 240 --jobs 8
```

## 128-cell results

The small arena used 24 fresh, matched scenario seeds and two-site spacing.
Removing encounter loss raised timely replies from 68 of 96 to 96 of 96.
All 68 readings delivered under both conditions matched in value and time.
On ordinary transport, factoring the observation forecast lowered log loss
from 1.019 to 0.757 across the same forced probes and waits, while cause Brier
score moved from 0.720 to 0.713. Always probing improved cause calibration
with more reliable delivery but lost net service after fees.

Without the extra scoring workload, idle service was already 100% and
knowing the cause added no utility. Under the stressed workload, idle delivery
was 79.2% and the fixed policy delivered 94.6%. The cause-informed control
delivered 97.0% and improved net utility by 0.133 units per trial over the
fixed policy (95% paired seed-bootstrap interval 0.090 to 0.179).
The learned policies selected the fixed policy's intervention in this assay.
Pausing an internal draw deferred work, but did not reliably raise measured
reserve across seeds. Net reserve includes compensatory tissue dynamics.

[Stressed workload trial records](internal-model-128.json.gz) ·
[Light workload trial records](internal-model-128-light.json.gz)

## 2,056-cell results

Each spacing used 16 fresh scenario seeds with four cause forks per seed.

| Spacing | Requests launched | Timely replies with ordinary transport | Timely replies with encounter loss disabled | Replies after deadline with encounter loss disabled |
| --- | ---: | ---: | ---: | ---: |
| 4 sites | 64/64 | 36/64 | 64/64 | 0/64 |
| 28 sites | 48/64 | 0/64 | 28/64 | 20/64 |

Removing encounter loss allowed more of the same physical measurements to
arrive. The 28-site arm still faced a launch affordability limit and a
round-trip deadline. All 36 jointly timely four-site readings matched in
content and time. At four sites, shutting off encounter loss improved the
always-probe cause Brier score from 0.633 to 0.557. The extra service under
that policy did not cover the probe and response costs.

On ordinary transport at four sites, factoring observation and delivery
reduced next-observation log loss from 1.202 to 1.002 across the same forced
actions, and cause Brier score from 0.722 to 0.707. At 28 sites with ordinary
transport, cause Brier stayed near 0.746 under both models despite a better
observation forecast. A more accurate description of what the tissue can
observe is only one part of a useful cause model.

Fixed preparation delivered 92.9% of offered essential work, and the
cause-informed control delivered 96.4%. Knowing the cause improved net
utility by 0.173 units per trial (95% paired seed-bootstrap interval 0.105 to
0.250) over fixed preparation. The factored policy's net difference was
−0.006 units (−0.062 to 0.048), and the lookup policy's was +0.022 units
(0.000 to 0.060). Both generally chose preparation, sometimes switching to
curtailment after the local follow-up, and neither chose to buy a remote
probe in this held-out cohort.

A paid pause changed reserve by +0.154 units relative to waiting in the
internal-draw forks and −0.106 in the external-only forks at tick 13. The
separation was weaker in the 128-cell control. Direct inlet and own-work
measurements could be less ambiguous than net reserve, which also reflects
gifts and compensation. A moving disturbance or a causal swap of model
contents would need its own study.

[2,056-cell trial records](internal-model-2056.json.gz)

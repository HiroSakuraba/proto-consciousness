# Learning a reserve goal

This study asks whether two copies of a tissue can use the same regulatory
rules to defend different reserves after different histories. It models a
reciprocal dependence between physical fuel and stored regulation. The
carrier state controls how the tissue divides fuel between work and storage.
Fuel in the reserve or the incoming surplus pays to renew that state.

## How the target is acquired and maintained

The tissue starts with a fixed minimum reserve of 0.50 units and three
local carriers. Each carrier can hold the same estimate of a completed
inlet shortage. A local sensor accumulates the amount of missing fuel until
the inlet recovers, and then updates the estimate by exponential smoothing.
The readout takes the median estimate across the three carriers and adds
the reserve floor, with a physical cap of 3.20. The regulator stores surplus
when below its target and releases fuel to optional work when above it.
It pauses both corrections within a 0.025-unit tolerance. Essential work
has priority at all times.

The carriers lose 4% of their signal per tick without renewal. When powered,
the shared reserve or available inlet surplus pays 0.0036 units per tick
to rewrite the median into all three carriers. A shortage observation can
write after the inlet returns, even if the reserve was exhausted. The
renewal-blocked arm pays the same charge in the matched test while the
signal decays. Redundancy, the readout, and the learning rule are designed
parts of the architecture. A specific higher reserve is acquired from the
inlet history. Selective evolution and the energetic implementation of the
shortage sensor are outside this model.

## Causal test

The two acquisition histories receive the same total inlet fuel within each
cycle. One has regular supply. The other has complete interruptions paid
back by larger receipts. Both then experience a 28-tick common washout.
The measured copies start the 56-tick challenge with identical body rules
and the same incoming supply. Within each paired condition they start with
either 0.20 units of reserve or 2.80 units. Changing a starting reserve is
an explicit setup intervention. Only the carrier state transfers between
copies. The controller receives no history label or fitness score.

There are 48 paired seeds and 192 trials per intervention across the two
histories and two starting reserves. The displayed gap is the prior
interruption group minus the prior steady group, averaged over starting
sides. The reported intervals bootstrap whole paired seeds. Settling means
the reserve remains within the tolerance for all of the last 12 ticks,
without any corrective intake or release in that period.

| Intervention | Mean defended reserve gap | Settled trials |
| --- | ---: | ---: |
| Retain each learned state | +1.193 | 192/192 |
| Swap only the carrier states | −1.193 | 192/192 |
| Erase all three carriers | 0.000 | 192/192 |
| Erase one carrier | +1.193 | 192/192 |
| Block renewal and keep its energy cost | +0.165 | 96/192 |

With its own memory, the steady-history tissue defended approximately 0.50
units from both directions. The interruption-history tissue defended about
1.69. Swapping the traces reversed the result on physically matched bodies.
The two surviving carriers restored the erased carrier under the normal
rewrite rule. The retained-state gap had a paired 95% interval of 1.152 to
1.234 units. The renewal-blocked trial still had a fading target in the
interrupted group at the end of the window.

## Separate fitness check

A fixed target of 2.95 units won a nine-target sweep on 16 independent
development seeds. The fixed controller avoids the charge for trace
maintenance. The acquired and fixed controllers start with the same
physical reserves and fuel supply. They face a quiet lead-in and either
steady supply or held-out sequences with longer complete interruptions
and partial shortages. Net service weights optional work by 0.15 and
deducts transfer and maintenance costs. Scores omit any residual value of
fuel still stored at the end.

| Holdout | Learned minus fixed net service | Learned shortfall | Fixed shortfall |
| --- | ---: | ---: | ---: |
| Steady | −0.369 | 0.000 | 0.000 |
| Interrupted | −1.782 | 1.457 | 0.038 |

The learned regulator defended a history-dependent reserve. Its smoothed
estimate of prior shortages left too little in reserve for the longer
holdout interruptions. The larger fixed reserve delivered more essential
service, and the trace-based regulator paid for maintenance even in the
steady condition. The fitness result averages the cohort under this
particular fuel cost and scoring horizon.

## Reproduce

```bash
set -o pipefail
python -m proto_consciousness.reserve_goal_study --seeds 48 --start 1900 --development 16 \
  | gzip -n -9 > docs/experiments/reserve-goal-results.json.gz
```

The [result archive](reserve-goal-results.json.gz) records the 960 goal
challenges, 96 paired fitness comparisons, and 40 complete example
trajectories. The maximum energy-ledger discrepancy was below
`1.6e-14` fuel units.

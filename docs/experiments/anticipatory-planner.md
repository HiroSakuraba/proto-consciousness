# Physiological observer and deadline-aware planner

This experiment puts the spatial front forecast behind an actual controller
on the same 2,056-cell body. The evaluation uses physically settled
essential work, including the costs of acquiring and acting on evidence.

## Observer and actions

The ledger observer tracks local reserve, the body's own optional-work
command, and the signed changes from gift settlement and requests. An
optional paid inlet read measures available external supply before the
body's preparation boost. The reserve-only ablation receives the reserve
trend and the same spatial reports as the ordinary spatial ledger arm.
The external cause, true arrival time, and future sensor events are visible
to the environment and the scorer only.

At each tick the planner considers waiting, preparing, curtailing optional
work, buying an inlet reading, or requesting a remote reading when available.
A compact forward balance projects essential work over nine ticks for
alternative front onsets. Its two-outcome sensing score estimates the
possible benefit of changing the response after getting a reading. It
discounts this benefit when the estimated reply misses the first useful
deadline, and includes launch and uptake costs. The internal outcome
rollout is approximate. It uses the current gift balance with shrinkage and
a residual term for upkeep and production. The experiment scores the chosen
actions in the real simulator, where these quantities evolve.

Preparation and curtailment are individually limited to one paid nine-tick
action per episode. The active controller may buy up to three local inlet
samples and send at most one cross-body query. Automatic spatial reports
are separate paid messages.

## Comparisons

- **Fixed** uses the best scheduled preparation time or no preparation,
  selected using only development seeds.
- **Reactive** can prepare when its reserve falls near the alarm floor.
- **Threshold** adds automatic spatial reports and an arrival-probability
  threshold to the reactive rule.
- **Reserve planner** uses automatic reports with the reserve-only model.
- **Ledger planner** separates own work and gifts and uses the same automatic
  report mechanism.
- **Selective ledger** can use spatial reports, but sends at most three.
  Each launch must have positive estimated value after the deadline and
  transport cost. The estimate is a conservative heuristic using the local
  detection time, source geometry, and a nominal travel speed.
- **Local ledger** uses the same local physiological model with no spatial
  messages. **Periodic sensor** is its matched comparison, with additional
  paid local reads at fixed eligible times.

The held-out set pairs each seed across approaching fronts with new speeds,
headings, station layouts and lesions, local transients, retreating fronts,
internal draw, and mixed draw with a front. The work schedule is announced
and identical across worlds. We report completed essential work and net
utility separately. For net utility, subtract action, sensing and transport
energy, plus 0.15 times deferred optional work. The paired confidence
interval resamples seeds, keeping the eight matched scenarios together.

```bash
PYTHONPATH=src python -m proto_consciousness.anticipatory_planner_study \
  --seeds 12 --start 500 --development 6 --jobs 8
```

## Held-out results

The 12 held-out seeds provided 96 episodes per policy. The fixed control
selected tick 27 on six separate development seeds.

| Policy | Essential work delivered | Mean energy cost | Mean net utility |
| --- | ---: | ---: | ---: |
| Fixed preparation | 97.88% | 0.240 | 15.441 |
| Reactive preparation | 98.04% | 0.240 | 15.466 |
| Spatial warning threshold | 97.56% | 1.784 | 13.845 |
| Reserve-only planner with reports | 97.59% | 1.884 | 13.742 |
| Ledger planner with reports | 99.11% | 1.809 | 13.977 |
| Selective spatial ledger | 99.32% | 0.915 | 14.904 |
| Local ledger | 99.53% | 0.265 | 15.588 |
| Local ledger with periodic paid inlet reads | 99.44% | 0.370 | 15.470 |

With the same automatic reporting rule, the ledger planner gained
0.235 net units over the reserve-only planner (95% paired seed-bootstrap
interval 0.223 to 0.246). It curtailed work in 24 episodes, the mixed and
internal-only cases, while the reserve-only model curtailed in all 96.

Selective reporting cut mean communication energy from 1.544 to 0.650
units per episode and recovered 0.927 net utility relative to automatic
reporting (95% interval 0.883 to 0.976). It still trailed the local ledger
by 0.684 units (95% interval −0.724 to −0.651). The planner chose no
two-way remote queries in this workload. A forced-query regression test
checks the full paid request and reply path separately. The full-body outcomes primarily compare the
automatic, selective one-way, and local-only policies.

The local ledger gained 0.147 net units over fixed preparation (95%
interval 0.134 to 0.160) and 0.122 over reactive preparation (95% interval
0.117 to 0.128). The gain was concentrated in mixed faults, where the local
ledger gained 1.412 units on average over fixed preparation. It lost 0.189
units on internal-only faults. Scheduled preparation already served all
essential work in the other six families in this cohort, leaving no
additional service for improved warnings to save. The subjects are
synthetic worlds with the same announced work schedule. Effects can change
with the relative value of optional work or a less predictable schedule.

The active local controller chose no paid inlet reads. Buying three
scheduled reads per trial reduced net utility by 0.118 units compared with
the active local ledger. This comparison leaves open the value of a
well-timed inlet read when inlet, own work, and incoming gifts disagree.

[Compressed trial data](anticipatory-planner-2056.json.gz)

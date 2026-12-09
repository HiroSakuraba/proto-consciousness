# Repair after a second lesion

One fuel network suffers two lesions without a reset. The first cuts its
direct supply link. The second cuts the detour that took over. A nearby
backup corridor is either intact or cut behind its final relay. A farther
corridor and a potential bridge can restore sustained service in both cases.
The backup's condition makes the difference between a useful short detour
and a long wait. The first interrupted receipt at the load is identical in
the paired worlds.

## Arena and accounting

The arena uses compact graphs of 12 to 22 active cells. It sweeps the long
corridor over 8, 12, and 16 hops while the bridge always spans the same two
endpoints. The two nearer corridors vary independently of that sweep, and
the time between lesions varies by seed. Paid requests travel backwards
through surviving contacts at one hop per tick. The first request that
reaches the depot claims the pump. Fuel returns one hop per tick and loses
1.5% per forwarded hop. The pump has a common loss interlock in every arm.

A bridge requires a scout, approval from both endpoint reserves, five build
ticks after scout delivery, and maintenance at both ends. Construction
costs 0.30 units per endpoint at every corridor length. A finite optional-work
allocation can be diverted to essential work at 90% efficiency. This local
allocation supplies a buffer during an interruption. Sustained recovery
requires incoming fuel. Each tick records fuel that reached the load and
essential work attributed to each route, separately from spill. The ledger
also charges signaling, lost or spilled fuel, conversion, construction, and
upkeep. Net service subtracts those costs and values deferred optional work
at 0.15 units per diverted unit.

## Comparisons

- **Adaptive timer.** Keep the receipt time learned during the first
  recovery. Give the replacement detour one extra hop in each direction
  before starting a bridge. The controller sees arriving fuel and elapsed
  time. The trial schedule and surviving topology stay in the environment.
- **Fresh timer.** Reinitialize the controller when the second lesion is
  applied, with a 10-tick starting threshold. Yoke the graph, reserves,
  already-paid fuel in flight, and optional allocation to the intact trial.
  The receipt time is the only learned state in this controller.
- **Frozen repair mode.** Keep the first lesion's repair mode while allowing
  the detour network to discover and use a different surviving corridor.
- **Fixed and reactive controls.** Commit to detouring or bridge scouting
  at the second outage, or start a detour and scout the bridge after a fixed
  wait. Select that wait from 0 through 13 on development seeds. A zero-tick
  wait launches both requests as soon as the supply miss is observed.
- **Paid inspection.** A one-hop query asks the backup's last relay to check
  its adjacent upstream contact. The controller sees the reply after two
  ticks. A closed contact starts bridge scouting early. An open report buys
  two more ticks before fallback. Both hops cost 0.006 units. The synthetic
  channel schedules 10% dropped replies and 10% incorrect replies in
  expectation. The masked arm sends and pays for the same traffic and the
  controller ignores the returned value. This tests the value of using the
  evidence under a fixed query rule.

## Acceptance and reproduction

The development run chooses the strongest blind baseline and picks a baseline
action separately for each backup condition to form the cause-informed
control. The held-out arena must offer at least 0.25 more net units per trial
to the cause-informed control, and the preferred action must differ by
condition. Adaptive policies are scored only after that gate passes. The
oracle has access to the backup condition and uses the same physical
actions and ledger as the controls. It chooses among the tested baselines.

Recovery is the first tick of eight consecutive ticks with at least 90% of
offered work served. It counts as timely when that run begins by tick 15 of
the second lesion. The archive also records the confirmation tick. Intervals
use a paired bootstrap over scenario seeds, keeping all three corridor
lengths and both worlds together for each resampled seed.

```bash
set -o pipefail
python -m proto_consciousness.second_lesion_study --development 16 --seeds 48 --start 900 \
  | gzip -n -9 > docs/experiments/second-lesion-results.json.gz
```

## Held-out results

The cause-informed control chose the detour with the backup open and the
bridge with the backup cut. It beat the strongest blind baseline, fixed
bridge, by **0.328 net units** per episode (95% interval 0.279 to 0.377).
The calibrated reactive arm chose a zero-tick wait. Each backup condition
had 144 matched episodes per policy, clustered across 48 held-out seeds.

| Policy | Backup open, timely recovery | Backup cut, timely recovery | Mean recovery onset with backup cut | Mean net service across both worlds |
| --- | ---: | ---: | ---: | ---: |
| Frozen repair mode | 144/144 | 0/144 | 24.0 | 7.238 |
| Fresh timer | 144/144 | 0/144 | 17.3 | 7.756 |
| Adaptive timer | 144/144 | 144/144 | 14.0 | 8.784 |
| Paid inspection with masked reply | 144/144 | 144/144 | 14.0 | 8.772 |
| Paid inspection | 144/144 | 139/144 | 11.2 | 9.359 |
| Calibrated reactive | 144/144 | 144/144 | 8.0 | 9.486 |
| Fixed bridge | 144/144 | 144/144 | 8.0 | 9.832 |
| Cause-informed control | 144/144 | 144/144 | 8.0 | 10.160 |

All adaptive trials used the near detour first. With the backup open, they
switched to that corridor and it supplied 94.7% of second-lesion service.
With the backup cut, they commissioned a bridge in all 144 trials. The bridge
supplied an average of 88.8% of second-lesion service. The frozen mode still
restored sustained service through the long corridor in all 144 trials, at
ticks 16, 24, or 32 depending on corridor length. The adaptive timer gained
1.546 net units over frozen repair and 1.028 over the fresh timer across
both worlds. It trailed the strongest blind baseline by 1.048.

Acting on the paid reply gained 0.587 units over the masked reply (95%
interval 0.405 to 0.764). The observed split within each condition was 107
correct replies, 20 incorrect replies, and 17 lost replies. Incorrect
reports led to 20 unnecessary bridge builds when the backup was open and
five missed deadlines when the backup was cut. Fixed bridge led the paid
inspection arm by 0.473 net units (95% interval 0.331 to 0.618). This
establishes a switch between physical repair mechanisms in one tissue and
a causal contribution from a paid observation, with a performance gap to
the strongest baseline.

The run uses contact-based pressure requests and a learned timer. It leaves
the effects of fast stress sharing, slower chemical diffusion, regulatory
memory, and strain-driven conductance for separate interventions. The
largest energy ledger discrepancy across the archived cases was below
`1e-12` units.

[Compressed per-tick trial data](second-lesion-results.json.gz)

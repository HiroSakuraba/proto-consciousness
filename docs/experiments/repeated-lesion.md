# Five lesions on the same body

A paid continuity check raised net service across five successive lesions.
Carrying a belief from the previous lesion helped the body meet more
deadlines when a new reply was missing. Its incremental gain in net service
was small and uncertain. Bridge then detour retained the best deadline
record among controllers without cause information.

## Arena and shared budget

Each episode starts with six trunk-service ticks. The same body then
faces five lesions, each followed for 64 ticks. Damage removes the service
interface and any bridge in use, and the environment accounts for fuel
spilled from the damaged conduits. The short backup corridor may be
available after each lesion. The first backup condition is balanced in
expectation and the condition flips between lesions with probability 0.85.
Both conditions leave a long detour and a potential bridge. Paired runs use
the same damage sequence and probe draws. The first dry receipt after
each lesion gives the controller no distinction between the two conditions.

Depot fuel, optional stock and the finite conversion allowance carry
forward on one ledger. Endpoint reserves can recharge at a lesion from a
shared 4.16-unit bank, capped at their original 0.52 units each. This bank
is paid into the episode at initialization. Every controller starts with
the same 135-unit depot, optional allocation, conversion limit and port
bank. The larger initial fuel budget is a design change from the endurance
study. All depots retain fuel through the fifth lesion, so these runs
exercise recurring repair and maintenance under finite supply.

## Controllers

- **Detour** issues the ordinary paid request along surviving corridors.
- **Bridge then detour** starts a bridge on the first observed miss. Once
  the bridge has supplied work, another dry receipt triggers the detour.
- **Paid inspection** starts a detour and sends a paid continuity request
  at each lesion. Its prior probability of a cut backup starts at 0.5.
  A posterior above 0.60 triggers a bridge. A detour still missing its
  expected receipt after nine ticks triggers a fallback bridge.
- **Inspection with history** uses the same request, reply, thresholds,
  and costs. It carries its previous posterior forward under an assumed
  flip probability of 0.80. It updates with the current reply when one
  arrives. The filter estimates the current backup condition. Its flip
  probability is fixed in advance.
- **Cause-informed control** sees the backup condition and commits to the
  detour if it is open or bridge then detour if it is cut. It uses the
  same physical repair options and pays the same repair costs.

## Results

The study uses 48 independent seeds and three long-corridor lengths,
giving 144 matched bodies and 720 lesion windows per controller. Timely
recovery uses the previous criterion of eight consecutive ticks with
at least 90% service, starting by tick 15. Net service uses the same costs
as the earlier tests, including lost fuel and deferred optional work.
Confidence intervals resample seeds, preserving all corridor widths and
the entire lesion sequence within each draw.

| Controller | Mean net service across five lesions | Timely repairs |
| --- | ---: | ---: |
| Detour | 66.970 | 351/720 |
| Bridge then detour | 81.348 | 720/720 |
| Paid inspection | 86.009 | 651/720 |
| Inspection with history | 86.139 | 675/720 |
| Cause-informed control | 87.697 | 720/720 |

Paid inspection gained **4.661 net units** over bridge then detour (paired
95% interval 4.137 to 5.169), with 69 additional late repairs. Inspection
with history gained **0.131** over inspection with a fresh prior (95%
interval −0.106 to 0.345). History led to 30 earlier bridge scouts, all
after missing replies. In 24 of those windows the backup was cut and the
earlier scout restored the deadline outcome. In the other six the backup
was open and the early scout was unnecessary. The two inspection arms
saw the same replies and paid the same sensing costs.

The result supports buying a current observation when net service is the
objective. It shows a deadline benefit from the carried belief under
the tested transition pattern. Its net benefit and transfer to unfamiliar
damage sequences remain open. The maximum energy-ledger discrepancy
was below \(1.1 \times 10^{-12}\) units.

```bash
set -o pipefail
python -m proto_consciousness.repeated_lesion_study --seeds 48 --start 1200 \
  | gzip -n -9 > docs/experiments/repeated-lesion-results.json.gz
```

[Per-lesion trial data](repeated-lesion-results.json.gz)

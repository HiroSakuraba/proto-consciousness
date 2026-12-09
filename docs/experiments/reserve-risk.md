# Revision of a learned reserve target

The [acquisition study](reserve-goals.md) shows that inlet history alters the
defended reserve. This follow-up tests whether the same body can raise its
reserve when interruptions begin and return the surplus to optional work
once reliable supply resumes.

## Protocol

Each body starts with 0.50 units of reserve. Over one episode it experiences
48 steady ticks, an interval with repeated shortages, and 88 steady ticks.
The regular profile uses complete and partial interruptions. The clustered
profile places two shortages close together with a short replenishment
interval. Paired policies see the exact same inlet sequence and use the
same transfer and actuator rules. The reserve, carrier signals, and
shortage history carry across phase boundaries. Controllers see receipts
and elapsed time since shortages. They receive no phase or profile label.

| Policy | Reserve rule |
| --- | --- |
| Original learner | Update a smoothed mean of completed shortages. Renew the learned value during quiet supply. |
| Revising mean | Keep the same mean update. After 14 consecutive well-supplied ticks, relax the learned amount by 4% per tick. |
| Risk-sensitive revision | Move 60% of the way toward a larger observed shortage and 12% toward a smaller one. Use the same quiet relaxation as the revising mean. |
| Reactive | Add recent delivered-fuel deficits to the reserve floor. Select the lookback window on development seeds. |
| Fixed | Keep the previous 2.95-unit target or the target selected from nine candidates on development seeds. |

The carried-state policies pay 0.0036 fuel units per powered tick for
carrier renewal, as in the acquisition assay. The fixed and reactive
controls omit that charge. The reactive controller's recent receipt window
is available without an additional recording cost. The more aggressive
upward update is an asymmetric smoother. It offers extra protection against
larger events without assuming a calibrated shortage probability.

The fitness score values optional work at 0.15 units per fuel unit and
deducts transfer and maintenance costs. For the comparison below it credits
terminal reserve above the shared floor at the optional-work rate. That
gives leftover fuel a value even when it has yet to be spent on work. The
archive also reports scores before the terminal credit.

## Results

The evaluation uses 48 independent seeds, with 96 episodes per policy across
two profiles. Paired intervals resample each seed together with both of its
profiles. Development used 16 separate seeds and selected a 64-tick reactive
window and a fixed reserve of 3.20. A bidirectional response requires the
mean reserve in the last 24 shortage-phase ticks to rise by at least 0.25
above the first steady phase and fall by at least 0.25 in the second steady
phase. The second steady phase must also release at least 0.25 units.

| Policy | Responded both ways | Essential shortfall | Optional work | Carrier maintenance | Net with terminal credit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original learner | 0/96 | 4.058 | 34.008 | 1.075 | 107.239 |
| Revising mean | 88/96 | 4.069 | 35.363 | 1.075 | 107.230 |
| Risk-sensitive revision | 94/96 | 2.643 | 33.875 | 1.096 | 108.386 |
| Reactive | 96/96 | 1.477 | 33.855 | 0.000 | 110.604 |
| Fixed at 2.95 | 0/96 | 0.032 | 29.944 | 0.000 | 111.811 |
| Fixed selected on development | 0/96 | 0.011 | 29.669 | 0.000 | 111.824 |

The risk-sensitive target moved from **0.50** to **2.23** and returned to
**0.61** across the three phase tails. The regulator released **1.64** units
to optional work after supply stabilized. Against the revising mean, which
uses the same quiet rule, risk-sensitive revision reduced essential shortfall
by **1.426** units (paired 95% interval 1.353 to 1.501). This compares the
effect of changing how strongly the controller responds to a large shortage
while retaining the same mechanism for relaxing the learned target.

The fitness benchmark remains unmet. The risk-sensitive regulator trailed
the tuned fixed controller by **3.438** net units (95% interval 3.325 to
3.554) and the reactive controller by **2.218** (2.134 to 2.310). The high
fixed reserve filled during the quiet lead-in, and the tested work demands
made preventing expensive shortages worth holding that fuel. The learner
released fuel after recovery, but spent more of the interrupted phase
underbuffered. Those are separate observations about goal revision and the
fitness of this specific rule.

## Reproduce

```bash
set -o pipefail
python -m proto_consciousness.reserve_risk_study --seeds 48 --start 2300 --development 16 \
  | gzip -n -9 > docs/experiments/reserve-risk-results.json.gz
```

The [archive](reserve-risk-results.json.gz) contains phase summaries for
all 576 episodes and complete traces for 12 representative episodes. The
maximum energy-ledger discrepancy was below `2e-14` fuel units.

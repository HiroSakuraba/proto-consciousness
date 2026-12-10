# Mitochondrial brownouts, fusion, and learned capacity goals

The same simulated body faces a substrate shortage and a loss of working
mitochondrial capacity. The second disturbance moves to a different cell.
Both causes start with the same essential-service deficit at a given severity.
The assay counterbalances the order and shares the severity and noise draws
across all arms within each episode. The focal cell is the active patch in
each window. Other cells retain their organelle state between windows.

## Protocol

- **Physiology.** Fuel and working conversion capacity jointly limit delivered
  service. All arms start with equal fuel, mitochondrial mass, working mass,
  and equivalent aggregate output. A paid repair can stage replacement material
  from a finite depot. A paid bypass delivers fuel over a separate route.
- **Fusion.** Two pools in the same cell can join at the recipient site.
  Fuel pays for the relocation and fusion. The joined pool preserves the
  sum of both mitochondrial mass and working mass. Moving capacity toward
  essential work can leave less capacity available at the optional work site.
  While replacement material is in transit, or if it leaves a deficit, the
  cell evaluates candidate unions against local fuel and service. It merges
  once per repair when two ticks of predicted benefit would cover the cost.
  The single-pool control can pay the same cost to concentrate its output.
- **Inference.** A noisy upstream inlet reading arrives after one tick per hop.
  The focal cell can also use a paid load-test pulse and observe the resulting
  change in output. The forecast stores action outcomes from development
  encounters with balanced exploration. It sees measured results and costs.
  The held-out controller can add its first encounter’s outcome before the
  second. Erasing the forecast preserves the current body and switches to the
  reactive pulse rule. The frozen control keeps the development forecast.
- **Decision gate.** Run the oracle and fixed-policy arms first. The oracle
  must gain more than 0.25 score units over the strongest fixed policy, and
  the relative value of redirecting and repairing must reverse by more than
  0.25 units across causes before learned policies are evaluated.
- **Distance and lead time.** The reach assay sweeps one, two, and four hops
  and two, four, and seven ticks of lead time. A bin passes the protection
  contrast if the intact forecast gains at least 0.10 protected ticks over
  the erased forecast and the paired score interval is positive. A parallel
  sham sweep measures commitments in the absence of any failure.
- **Capacity goal.** A separate challenge trains the reserve-study carriers
  on replete throughput readings after repeated mild or severe capacity
  damage. Both transplant recipients start with identical damage, fuel, and
  geometry. Maintenance consumes current inlet fuel and donor mass. The
  challenge measures whether defended capacity follows the transplanted
  trace and how much optional work the maintenance payment displaces.

Second-window score equals essential service plus 0.25 times optional work,
less 0.40 per unit drawn from the fuel depot and 0.25 per unit of working
material drawn from the donor depot. Bootstrap intervals resample whole
held-out seeds with both orders and all bin comparisons kept together.

## Reference run

Three pools per cell, 36 development seeds, and held-out seeds 30000–30015
produced 288 paired two-brownout trials and 144 sham trials.

| Contrast on the second brownout | Mean score gain | Paired 95% interval |
| --- | ---: | ---: |
| Oracle vs. strongest fixed policy | +0.754 | +0.696 to +0.811 |
| Learned vs. reactive, which always probes locally | +0.352 | +0.221 to +0.476 |
| Learned vs. no probe | +0.095 | −0.088 to +0.351 |
| Learned vs. frozen forecast | 0.000 | 0.000 to 0.000 |
| Multiple pools with vs. without fusion | +0.030 | +0.025 to +0.035 |
| Multiple pools with fusion vs. adaptive single pool | 0.000 | approximately 0.000 |

The learned arm probed in 50% of second brownouts and fused in 30.6%.
Its two repairs matched the two causes in 77.4% of trials, compared with
96.9% for the reactive pulse rule. Six of nine distance-and-lead bins
passed the protection contrast. The learned policy also made premature,
paid repair commitments in 126 of 144 sham trials. Its apparent reach
comes with poor selectivity for real events.

The severe-history trace defended 0.977 working capacity versus 0.829 for
the mild-history trace. Swapping the traces transferred the defended level.
Erasing the trace returned it to 0.760. The severe-history tissue’s maintenance
spend displaced an average of 0.132 units of optional work in the same
post-repair states.

Maximum fuel ledger error was 5.33 × 10⁻¹⁴. Both mitochondrial ledgers closed
to within 1.78 × 10⁻¹⁵.

## Reproduce

```bash
python -m proto_consciousness.mitochondrial_brownout_study --seeds 16
python -m proto_consciousness.mitochondrial_brownout_study --seeds 16 --format json
python -m pytest tests/test_mitochondrial_brownout_study.py -q
```

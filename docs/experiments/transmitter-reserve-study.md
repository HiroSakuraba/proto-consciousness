# Does advance warning pay when fuel is costly to hold?

The [first transmitter study](transmitter-study.md) found that a large fixed reserve could beat the tested chemical controller. This experiment charges 7% of fuel held after service each tick and checks whether advance warning can earn back its preparation costs. A second comparison cancels the carrying charge and retunes the oracle and local controllers on the same calibration worlds.

## Setup

A 24-cell sheet experiences eleven disturbance opportunities. The first six are for learning and the last five are for evaluation. At each opportunity a local shortage begins at one edge. It either stops there or sweeps across the sheet. The two possibilities share the same initial event. The first and second periods cut links on different seams, and the old damage remains. Three profiles cover clean transmission, added chemical noise, and reversal of the direction of propagation during evaluation. The reversal changes how the cells first encounter a moving shortage. Every cell can see its own inlet and shares fuel through the same local transfer rule.

All chemical arms use the same physical release and pay from local inflow on shortage onset. The signal diffuses and decays through live contacts. A learned receptor uses local concentration to predict whether its own shortage will begin within the next five ticks. It updates from observed local outcomes during the first period. The second period uses the resulting fixed gains, so performance measures transfer of what the cells learned. The reset control replaces the learned response with its initial bias during evaluation while keeping the physical history. The predictors receive neither the identity of the disturbance nor the experiment score.

| Arm | What triggers preparation |
| --- | --- |
| Local | Own shortage and tuned standing reserve |
| Stress sharing | Tuned threshold on delayed neighbor stress |
| Fixed chemical | Tuned threshold on chemical concentration |
| Learned chemical | Tuned threshold on probability estimated by each receptor |
| Reset | The learned arm through training, then its initial receptor response |
| Shifted chemical | The fixed arm with its second-period concentration shifted circularly by 45 ticks per cell. Release costs and the concentration distribution are matched. |
| Perfect warning | Knowledge that the cell’s own shortage will begin within five ticks, with the same preparation action and physical limits |

Four calibration seeds select common reserve and response thresholds for the comparison arms. Each threshold grid includes several reserve targets up to the physical cap. The score is essential service plus half the sum of optional work and the change in retained fuel during evaluation. Fuel spent on signaling, transfer, and storage reduces the resources available for those terms. Scores are compared using paired bootstrap intervals over 24 held-out seeds, with the three profiles averaged within each seed. The information criterion requires the lower 95% bound of the oracle’s improvement to exceed 0.25 score units against both local and stress sharing. The learning criterion additionally requires the adaptive arm’s lower bound to exceed 0.25 against local, stress, fixed chemical, and reset.

The oracle quantifies the value of perfect information for this particular preparation action. It is not an optimal control solver. The schedules are synthetic and recur in 34-tick windows. Controllers do not receive the schedule or time within a window. The shift is a readout perturbation that preserves each cell’s set of exposure values and their sequence up to the circular wrap. It does not attempt to match false alarm counts.

## Results

Across 72 held-out worlds, the information criterion passed and the learning criterion failed. Scores and service are mean units per evaluation period. Warnings and false alarms count cell-ticks where the policy prepared early.

| Arm | Score | Essential service | Timely warnings | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Local | 1313.32 | 847.42 | 0.00 | 0.00 |
| Stress sharing | 1294.13 | 870.04 | 89.00 | 395.93 |
| Fixed chemical | 1310.88 | 856.43 | 45.92 | 76.36 |
| Learned chemical | 1312.58 | 847.44 | 2.38 | 4.94 |
| Reset | 1312.82 | 846.98 | 0.00 | 0.00 |
| Shifted chemical | 1288.86 | 853.15 | 4.49 | 326.10 |
| Perfect warning | 1320.87 | 883.68 | 313.50 | 0.00 |

Perfect warning gained **7.55 score units** over tuned local buffering (95% interval 6.32 to 8.71) and 26.73 over stress sharing (24.60 to 28.66). With carrying cost set to zero, retuned perfect warning still beat the local arm by 4.44 (3.89 to 4.97). Advance warning has value in both versions, with a larger observed advantage when stored fuel costs energy.

The fixed chemical response gained **22.03 score units** over its timing control (19.15 to 24.70) with matched release cost. It delivered 9.00 more essential units than local buffering (7.60 to 10.34), while losing 2.44 on the composite score because additional preparation displaced optional work. The learned arm triggered on only 2.38 of 313.50 available warning cell-ticks on average. It lost 0.74 score units to local buffering (0.57 to 0.96 in favor of local buffering). The aggregate outcome therefore shows an opportunity for useful communication, a causal effect of timing in this assay, and a receiver that captured little of the available advantage.

Maximum fuel ledger error was 9.09e-12 units. Per-world output is in [transmitter-reserve-results.json.gz](transmitter-reserve-results.json.gz).

## Reproduce

```bash
python -m proto_consciousness.transmitter_reserve_study > transmitter-reserve-results.json
python -m pytest tests/test_transmitter_reserve_study.py tests/test_transmitter_study.py
```

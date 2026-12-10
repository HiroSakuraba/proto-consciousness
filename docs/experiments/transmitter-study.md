# One chemical signal across two shortages

This assay asks whether cells that start with the same release and response rules can learn to use one local chemical messenger to preserve essential service. The result measures short term plasticity of the sender and receiver in a distributed simulation. It can quantify response differences across cells. Establishing functional specialization would also require targeted perturbations and evidence that the differences persist or transfer.

## Arena and local rules

A 6 × 4 sheet runs for 112 ticks. Two shortages sweep across the same sheet. At each event, two horizontal links fail along one seam. The second event cuts links on a different seam, and the first cuts remain in place. The two waves vary in pace, onset by row, and duration. Four profiles cover clean signals, chemical noise, reversed wave direction, and lower inlet supply. Seeded conditions are shared across arms. The clean and noisy profiles use identical supply and lesion schedules.

Each cell has a local fuel store, essential demand, optional work, and gradient driven fuel exchange through adjacent contacts. Release uses that same fuel. At the next tick the signal decays and diffuses one hop through surviving contacts. A saturating receptor supplies a signed correction to the cell’s reserve target and can modulate re-emission. The adaptive receptor learns whether earlier ligand predicts a change from the last local shortage. The sender slowly adjusts release gain from its own shortage onsets. Learning uses local observations. The experiment supplies the same physiological primitives and initialization to every cell. It imposes no cell roles or role quotas.

## Comparisons and decision rule

| Arm | Behavior |
| --- | --- |
| Local | A common reserve target and local shortage response |
| Stress sharing | Delayed neighbor mean and maximum stress on live contacts, adapted from the existing valence rule |
| Fixed receptor | Fixed release, signed response, and baseline reserve |
| Founder | The adaptive arm’s starting settings held fixed from tick zero |
| Adaptive | Local sender and receptor updates throughout both events |
| Frozen | Updates stop at the second event |
| Reset | Release and response gains return to founder values at the second event. Physical state and previous observations carry over. Updates continue. |
| Blocked | Updates stop and the effect of receptor activation is blocked at the second event. The cells can still release in response to their own shortage. |

Fixed settings are selected on eight separate tuning seeds. The tuned local, stress sharing, and fixed receptor arms can each choose a higher baseline reserve. The fixed receptor grid includes zero response, which lets the tuning expose when storing fuel is more valuable than acting on a signal. The founder arm controls for matching initialization. Adaptive, frozen, reset, and blocked arms have identical trajectories up to the second event.

The whole episode score is essential service plus 0.45 times optional work and final fuel retained. Release and transfer losses reduce the fuel available to earn these terms. The decision rule requires the lower paired 95% interval for adaptive improvement to exceed 0.25 score units against each tuned arm, with a positive lower bound for essential service in the second window. The paired bootstrap treats each seed as a unit and averages its four profiles before resampling. The score is an experiment metric and local updates never see it.

## Results

The adaptive arm failed the performance criterion across 96 held-out worlds. These values are trial means.

| Arm | Whole episode score | Essential service in second window | Fuel per cell at local onset of second shortage | Release cost |
| --- | ---: | ---: | ---: | ---: |
| Local (tuned) | 760.83 | 236.48 | 0.950 | 0.000 |
| Stress sharing (tuned) | 761.33 | 235.32 | 0.904 | 0.000 |
| Fixed receptor (tuned) | 759.90 | 236.03 | 0.950 | 0.974 |
| Founder | 747.81 | 223.11 | 0.410 | 0.900 |
| Adaptive | 747.17 | 221.99 | 0.364 | 0.848 |
| Frozen | 747.18 | 221.99 | 0.362 | 0.827 |
| Reset | 747.71 | 223.02 | 0.409 | 0.893 |
| Blocked | 746.29 | 220.23 | 0.283 | 0.675 |

Blocking the receptor at the second event reduced essential service by 1.76 units in that window (paired 95% interval 1.63 to 1.88). This intervention also changes any re-emission driven by the receptor, so it estimates the effect of removing reception from the coupled system. Freezing updates after the first event made essentially no difference to second-window essential service. Resetting the learned gains actually improved it by 1.02 units (95% interval 0.95 to 1.09). The fixed founder also outscored the adaptive policy. Gain differences did arise across cells, but every learned response gain remained positive at the end of every held-out run.

The tuned local controller held its maximum reserve (0.95) without receiving signals. The tuned chemical controller chose the same reserve and zero receptor response. This environment lets cells hoard enough fuel to outperform the tested learner. That result gives a baseline for any follow-up using a real opportunity cost for sustained high reserves. The largest fuel ledger discrepancy was 3.89e-11 units.

Per-world data are in [transmitter-study-results.json.gz](transmitter-study-results.json.gz).

## Reproduce

```bash
python -m proto_consciousness.transmitter_study > transmitter-results.json
python -m pytest tests/test_transmitter_study.py
```

Defaults evaluate 24 held-out seeds × four profiles. The JSON records 96 paired worlds, per-arm energy and service, settings, confidence intervals, and the decision rule. Call `run_trial(..., trace=True)` to inspect individual cells by tick.

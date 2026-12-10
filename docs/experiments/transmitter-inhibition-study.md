# Recovery of inhibition after a strong transient

The [clearance study](transmitter-clearance-study.md) found that a timely report from one direct neighbor was more valuable than a strict veto requiring two reports. The follow-up tests a different proposal. A spatial rule checks whether nearby cells show compatible concentrations, and a local inhibitory state attenuates the resulting response. A large interference pulse can carry inhibition forward into the next useful signal.

This is an independent implementation of the mechanism described in Gemini’s summary, with its own tuning grid, equations, and seeded schedules. The measurements below apply to this implementation.

## Mechanisms and comparisons

Each arm uses the existing 24-cell fuel simulator. Onset pulses release 0.55 units of ligand. The field diffuses and decays through live contacts, with one tick between emission and reception. In the low-clearance arm a cell spends fuel to remove up to 8% of the ligand present after diffusion and interference. Lost release is still paid for. The spatial gate requires at least two neighboring cells above 0.03 concentration units and bounds focal concentration by 3.5 times the neighboring mean. This measures spatial agreement among concentrations.

| Inhibitory rule | Driven increment | Proportion carried forward per tick |
| --- | --- | ---: |
| Linear | 0.90 times drive | 0.76 |
| Capped | 0.30 times drive divided by 0.18 plus drive | 0.76 |
| Fast capped | Same cap | 0.43 |

The drive increases with concentration above 0.11 and with exposure lacking spatial agreement. The response is scaled by one divided by one plus four times inhibition. The cap and shorter carryover alter the intracellular response. They do not directly remove extracellular interference. Passive signaling and spatial gating alone are controls.

Six profiles include clean conditions, front reversal, 25% release dropout, persistent chemical background, sparse 0.70 site spikes, and bodywide 1.40 bursts. Four calibration seeds choose one common reserve and response threshold per arm across profiles. Evaluation uses 16 disjoint seeds, 96 paired worlds in all. Paired bootstrap intervals treat each seed as a unit averaged over profiles. A perfect-warning control checks the value of timely information in these same worlds. A separate diagnostic chooses each arm’s threshold to get closest to 15 timely preparation cell-ticks per calibration trial, at the same fixed baseline reserve. It compares active signaling when unconstrained tuning can choose silence. The study checks improvement over tuned local buffering on net score, with +0.25 as a reference margin, and reports essential service and false preparation separately.

## Recovery probe

A probe on intact contacts crosses isolated and coherent interference with otherwise identical weak warnings. The warning is a pulse from an upstream row. Its first arrival at a focal cell is sampled one to ten ticks after interference. Four matched inputs isolate the response to adding the same warning with or without prior interference. Recovery is the earliest sampled delay at which the warning contributes at least 80% of its clean response, and interference alone is below 20% of that clean response, at that and all later sampled delays. This is a response-level diagnostic. Whole-body performance uses the tuned action thresholds and all physiological costs.

## Held-out results

Contrasts below are against local buffering. Brackets give the paired 95% bootstrap interval. Recovery was evaluated separately for each signaling rule in the weak-pulse probe.

| Arm | Net score | Essential service | Isolated spike recovery | Coherent burst recovery |
| --- | ---: | ---: | ---: | ---: |
| passive | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 6 | >10 |
| spatial only | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 4 | 8 |
| linear zero | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | >10 | >10 |
| linear low | -0.57 [-0.67, -0.48] | -0.52 [-0.61, -0.43] | >10 | >10 |
| capped zero | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 9 | >10 |
| capped low | -0.57 [-0.67, -0.48] | -0.52 [-0.61, -0.43] | 9 | >10 |
| fast capped zero | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 4 | 8 |
| fast capped low | -0.57 [-0.67, -0.48] | -0.52 [-0.61, -0.43] | 3 | 7 |

### Direct comparisons between inhibitory rules

| Intervention | Net score | Essential service | False preparation cell-ticks |
| --- | ---: | ---: | ---: |
| capped zero vs linear zero | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| capped low vs linear low | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| fast capped zero vs capped zero | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| fast capped low vs capped low | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| linear low vs linear zero | -0.10 [-0.12, -0.09] | -0.06 [-0.07, -0.05] | +0.00 [+0.00, +0.00] |
| capped low vs capped zero | -0.10 [-0.12, -0.09] | -0.06 [-0.07, -0.05] | +0.00 [+0.00, +0.00] |
| fast capped low vs fast capped zero | -0.10 [-0.12, -0.09] | -0.06 [-0.07, -0.05] | +0.00 [+0.00, +0.00] |

Best mean score among the signaling arms: **passive, spatial only, linear zero, capped zero, fast capped zero**. The profile table shows passive.

| Profile | Score versus local buffering | Essential service versus local buffering | Timely preparation cell-ticks | False preparation cell-ticks |
| --- | ---: | ---: | ---: | ---: |
| clean | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 0.00 | 0.00 |
| reversed | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 0.00 | 0.00 |
| drop | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 0.00 | 0.00 |
| background | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 0.00 | 0.00 |
| extra | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 0.00 | 0.00 |
| burst | -0.47 [-0.55, -0.39] | -0.46 [-0.54, -0.38] | 0.00 | 0.00 |
### Active operating point

Each threshold was calibrated to approximately 15 timely preparations per trial. The evaluation counts show how closely that sensitivity transferred.

| Arm | Tuned threshold | Timely preparations | False preparations | Score versus local buffering |
| --- | ---: | ---: | ---: | ---: |
| passive | 0.704 | 8.81 | 49.64 | -3.10 |
| spatial only | 0.699 | 8.49 | 37.05 | -2.15 |
| linear zero | 0.432 | 13.30 | 43.50 | -1.91 |
| linear low | 0.500 | 12.89 | 63.39 | -2.56 |
| capped zero | 0.416 | 12.91 | 23.89 | -1.08 |
| capped low | 0.493 | 12.21 | 50.01 | -2.07 |
| fast capped zero | 0.464 | 12.59 | 64.20 | -2.90 |
| fast capped low | 0.503 | 12.64 | 99.57 | -3.99 |

Perfect warning versus local buffering scored +7.17 [+5.63, +8.82].

No signaling arm cleared the overall +0.25 score margin against local buffering. A faster isolated recovery is a mechanistic result. It can coexist with a smaller whole-body effect when repeated interference, false alarms, or unnecessary reserve holding dominate the budget. Bodywide bursts also change spatial agreement and can be mistaken for real warnings.

The largest fuel ledger error was 3.18e-12 units. The [raw results](transmitter-inhibition-results.json.gz) include the response traces at each sampled delay and all held-out outcomes.

## Reproduce

```bash
python -m proto_consciousness.transmitter_inhibition_study > transmitter-inhibition.json
python -m pytest tests/test_transmitter_inhibition_study.py
```

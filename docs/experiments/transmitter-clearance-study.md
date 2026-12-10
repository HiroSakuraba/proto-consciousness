# Paid clearance and local corroboration

This first follow-up to the [twenty-experiment battery](transmitter-battery.md) tests active removal of residual ligand and a local veto that lifts when two distinct adjacent sources report recent onsets. The remaining mechanisms are recorded below as a sequence of experiments.

## Method

The same 24-cell sheet faces moving shortages, shortages that stop near their origin, relocated contact damage, and reversals. The held-out profiles include single-source decoys, decoys that also reach several sources, unaddressed chemical interference, and an axial front where receiving two early reports can be harder. Oblique fronts can reach a receiver's two neighbors at different times. The world supplies no front label to the cells. During the first period the learning arms update from delayed observations of their own shortages. Their weights are frozen during evaluation.

Passive transport is shared by all arms. Uptake removes a fraction of residual ligand after local concentration stops rising or drops below a concentration threshold. Fuel for uptake comes from local inflow. The charge is proportional to ligand removed and enters the same ledger as fuel used for service. This is a simulated uptake analogue. It leaves passive decay in place and adds a paid removal term.

Each onset sends a port-specific pulse over live adjacent contacts. Its receiving endpoint maintains up to three ticks of recent observations. Multiple receptions from the same port renew that port's vote. No pulse can contribute twice to the distinct-port gate. The one-port and two-port arms pay for the same reads. The duplicate control matches release and observation costs and uses the gate's reserve and concentration settings. It exposes how readily a single report can pass if counted twice. The gate is an explicit receptor rule, which tests a mechanism before testing emergence of inhibitory cells.

Separate calibration seeds select reserve and warning thresholds using the same small grid for each signal arm. The perfect-warning reference receives the same five-tick window used in earlier studies. The principal measures are net score, essential service, timely warnings and false preparation cell-ticks. Paired intervals resample seeds across profiles. Profile averages and the full paired data are provided in the archive. A lower bound above 0.25 score units is the reference for a useful score improvement. Essential service is reported separately so a policy cannot hide lost warnings in lower preparation costs.

The direct pulse port carries adjacency-specific information in addition to the diffusing scalar. The one-port control helps distinguish the contribution of that information from the two-port veto. The harder decoys reveal the obvious residual ambiguity: two distinct neighboring sources can still report a disturbance that will stop before it reaches the receiver.

## Held-out results

All comparisons use 64 paired worlds from 16 held-out seeds. Brackets give paired 95% bootstrap intervals. False preparations and warnings count cell-ticks.

| Contrast | Net score | Essential service | False preparations | Timely warnings |
| --- | ---: | ---: | ---: | ---: |
| Perfect warning − local reserve | +7.68 [+6.97, +8.41] | +37.82 [+34.44, +41.31] | +0.00 [+0.00, +0.00] | +320.62 [+291.83, +349.98] |
| One direct port − local reserve | +4.30 [+3.68, +4.92] | +16.05 [+14.47, +17.67] | +50.19 [+46.70, +53.64] | +88.70 [+79.47, +98.17] |
| One direct port − passive diffusion | +4.45 [+3.80, +5.10] | +15.52 [+13.91, +17.16] | +47.78 [+44.36, +51.14] | +82.23 [+73.00, +91.61] |
| Uptake − passive diffusion | -0.23 [-0.26, -0.20] | -0.38 [-0.45, -0.32] | -1.97 [-2.39, -1.53] | -1.58 [-2.00, -1.19] |
| Learning with uptake − learning with passive diffusion | -0.18 [-0.20, -0.17] | -0.12 [-0.13, -0.11] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Two-port veto − one port | -3.39 [-3.88, -2.90] | -13.05 [-14.26, -11.81] | -42.09 [-44.95, -39.31] | -67.02 [-73.64, -60.05] |
| Two-port veto − duplicates at the same threshold | -3.26 [-3.76, -2.74] | -13.11 [-14.32, -11.87] | -44.89 [-47.72, -42.14] | -67.02 [-73.64, -60.05] |
| Uptake and veto − veto alone | -0.19 [-0.20, -0.17] | -0.13 [-0.14, -0.12] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

Paid uptake lowered mean background activation from 0.1295 to 0.0513, at a mean evaluation charge of 0.291 fuel units. The learned arms selected thresholds that yielded no timely preparations. Forecast calibration was similar. Brier score was 0.1088 with uptake versus 0.1089 for passive diffusion, and the small difference did not change the preparation decisions. The injected interference in the `electrical_noise` profile is additive noise in the ligand field.

The best tested release/readout combination was the one-port detector. The two-port veto prevented many false preparations but removed more timely warnings. Even with duplicated votes and the gate's tuned settings, the single-port evidence generated better net outcomes. Two observations can therefore inform confidence without justifying a hard veto on acting on one. The axial profile was particularly unfavorable to the gate because some receivers were downstream of only one early source. Oblique geometry and local direct observation are imposed features of the assay.

Maximum fuel ledger discrepancy was 4.09e-12. The [raw results](transmitter-clearance-results.json.gz) retain each profile and comparison arm.

## Proposed follow-ups

| Proposal | Comparison before integration |
| --- | --- |
| Fast response and slow modulation | Keep fast reserve triggering as a separate pathway. Route a slower trace only into the receptor learning-rate component of local modulation. Compare fixed learning rates, a slow-trace ablation with matched cost, and delayed versus intact slow traces. Evaluate prediction and false alarms through reversal and interference before coupling to workspace ignition. |
| Directed links and insulation | Give prospective links directed source and target endpoints. Track length, latency, attenuation, fuel upkeep, and delivered warnings independently of the fuel graph. Compare matched undirected and directed links, then compare equal wiring budgets with different insulation levels. Retire contacts based on whether local downstream outcomes validate the warnings. |
| Patch metabolic support | Compare a shared patch buffer with uniform cells under the same usable capacity, total input, and budget. First match carrying cost, then vary it as a separate factor. Introduce delivery latency and relocating demand. The shared buffer has no advance knowledge of the disturbance. |
| Local reflex and systemic response | Make a local policy compete with tiers that can communicate with a workspace and pay for a bodywide metabolic release. Compare stationary and crossing disturbances, false crossings, and lesions. Charge reception and release and account for refractory capacity in the fuel ledger. |

## Reproduce

```bash
python -m proto_consciousness.transmitter_clearance_study > transmitter-clearance.json
python -m pytest tests/test_transmitter_clearance_study.py
```

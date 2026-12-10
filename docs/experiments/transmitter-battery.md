# Twenty experiments on chemical warning and cellular roles

The [single-transmitter study](transmitter-study.md) and the [reserve-cost experiment](transmitter-reserve-study.md) established a gap between the value of timely information and the performance of the tested receiver. This battery checks which parts of the circuit contribute and whether local history produces useful specialization.

All experiments use 24 cells, eight 32-tick windows, four calibration seeds, and 16 held-out seeds. The same held-out seed is paired across arms and across conditions. Unless stated otherwise, measures use the final four windows. There are 320 seed-by-experiment evaluations with multiple arms and conditions per evaluation. These are simulated fuel and service values.

A cell uses local inlet and shortage history. Chemical signals diffuse through surviving contacts, decline with time, and cost fuel to release. Fuel has a carrying cost and can be used for essential service or optional work. The score is essential service plus the weighted optional work and change in retained fuel. Physical costs reduce the available fuel and are counted once. Perfect foresight and scheduled interventions are confined to their named controls. Learning gates use time-delayed local outcomes. Calibration seeds are disjoint from evaluation seeds.

## Methods and limits

- **1–6** compare warning horizons, early ambiguity, price regimes, receiver learning rules, response policies, and pulse history. The ambiguity test constructs identical histories until the first potential downstream inlet change. It checks separability under this causal model. The price sweep retunes both baselines separately. The other tests share a calibration arena. They use a finite grid of settings.
- **7–10** test four noise processes, reversal, continuity checks, and channel encoding. Extra pulses, burst noise, and background use the same expected injected amplitude per cell-tick. Dropout uses the same numerical rate for missing release, a different perturbation with different units. Continuity checks certify a missing local contact and trigger a reserve increase. They have no power to identify the cause of the next shortage. In the encoding test both arms spend the same total fuel per matched release, and the receiver sees two features. The single channel uses a full pulse for inlet failure and divides the load signal between two ticks. The dual channel spends the same amount in a separate medium. Its simultaneous transmission and spatial mixing differ. This comparison covers these two codes rather than bounding the information capacity of either encoding.
- **11–15** examine sentinel candidates, suppression, clearance, scouting, and state swaps. The model provides generic operations to every cell and updates their continuous settings by local history. Candidate selection uses the first four windows. Controls match exposure and degree when the arena supplies such a peer, and results include the covariates. The clearance control yokes aggregate effort each tick and distributes it by available inlet. Long contacts span three grid steps and charge for installation and upkeep. They use the simulator's one-step adjacency update. Fixed and random controls match the number and length of installed links and the schedule of expenses. State swaps preserve fuel and contact geometry; candidate pairs share contact degree, and their state difference is recorded.
- **16–20** separate loss of chemical communication from loss of fuel transfer, remove candidate cells, change switching costs, replay one warning under different reserves, and evaluate transfer. Injury logs service and release at surviving neighbors. It can test compensation, while identifying a successor role requires a larger targeted effect to begin with. Switching costs slow changes to a local trait and consume fuel when changes occur. Both policies’ response thresholds and the uniform policy’s fixed trait strength are tuned on separate seeds. The reserve replay includes a paid delivery commitment to another cell. Layout transfer locks calibration settings on the original geometry and tests the same local rules on a different geometry, with simultaneous shocks, a moved source, and a shifted cut. Local learning during the new body’s training window remains permitted.

The archive contains per-seed results and paired bootstrap intervals for the named primary contrasts. The intervals are descriptive across this battery; no multiple-comparison correction was applied. The 0.25-unit reference margin applies to score, with different metrics reported in their native units. Suppression and clearance effects show what locally regulated capabilities can do. Assigning biological cell-type names would require stronger tests of persistent, transferable function.

## Results

Parenthesized ranges are paired 95% bootstrap intervals. Signs are oriented as described in each row.

| # | Experiment | Held-out result |
| ---: | --- | --- |
| 1 | Lead time | 3 ticks gave the highest mean score in the 1–8 tick sweep. Five ticks versus local buffering was +7.61 (+6.29 to +9.02) score units. |
| 2 | Matched spreading and stopped fronts | The pre-arrival cue difference was zero in all pairs. Balanced early decisions were limited to chance under these matched observations. The first downstream inlet drop was 3.56 ticks after onset on average. |
| 3 | Cost of false alarms | The retuned chemical policy had a higher mean score in 6/8 settings. Its advantage ranged from -0.55 to +7.73 units. |
| 4 | Local rate learner | Score versus the original logistic learner was +1.56 (+0.95 to +2.17). Brier scores were 0.0949 for the rate learner, 0.1020 for the logistic learner and 0.1046 for the training base rate. |
| 5 | Cost-sensitive action | The stock-aware rule scored -0.69 (-1.30 to -0.13) against the tuned threshold on the same forecast. |
| 6 | Pulse shape | Adding short pulse history changed the score by +0.22 (+0.02 to +0.44) versus instantaneous concentration. |
| 7 | Noise | Burst noise changed the score by -49.85 (-53.16 to -46.47) versus clean signaling. Dropout changed essential service by -5.20. Extra pulses and background changed score by -53.67 and -53.93. |
| 8 | Direction reversal | Online updates versus frozen learning changed score by +0.52 (+0.04 to +1.13). Reset versus frozen changed the mean by -10.62. |
| 9 | Paid continuity check | In cut worlds selective checks versus no checks scored -25.23 (-27.61 to -22.67). They cost less than always checking, with a mean score difference of +5.74. |
| 10 | Two channels versus pulse timing | The separately tuned two-channel arm scored +0.72 (+0.14 to +1.42) at matched total release cost. The lower bound was below the 0.25-unit reference margin. |
| 11 | Sentinel candidates | Targeted muting versus mute control removed +0.31 (+0.00 to +0.62) timely warning cell-ticks. The interval included zero. Exact initial-degree and exposure matching was available in 16/16 pairs. |
| 12 | Local suppression | Blocking negative responses added +365.00 (+347.69 to +383.62) false preparation cell-ticks and +38.12 timely warning cell-ticks. Suppression improved the net score by +2.44 under this noise. |
| 13 | Local clearance | History-dependent clearance scored +12.91 (+11.47 to +14.34) versus aggregate-cost-matched uniform clearance. Blocking the highest training contributor instead of its match changed mean score by -3.78. |
| 14 | Long-range growth | Mutual scouting versus matched random links changed score by -0.21 (-0.53 to +0.08). The adaptive arm installed 15.88 links on average. |
| 15 | State swap | The swap reversed the initial trait contrast in 16/16 pairs. Score changed by -0.0004, so the transferred state failed to show a material functional effect. |
| 16 | Local reflex under partition | A signal-only cut during a crossing front cost +3.26 (+3.03 to +3.48) far-side essential units. Under a local-only shortage the corresponding far-side change was +0.00. |
| 17 | Injury | Removing a high-contribution candidate instead of its matched cell cost +0.01 (-0.08 to +0.08) essential units. The interval included zero, so the test did not establish a specialist vacancy or successful replacement. |
| 18 | Switching cost | Adaptive minus tuned uniform score ranged from -2.06 to -0.19. The largest cost produced no measurable trait spread across both direction regimes. |
| 19 | Identical warning, different fuel state | Out of two opportunities, the state-sensitive rule prepared 0.00 times when plentiful, 2.00 when depleted and 1.00 when fuel was already committed elsewhere. The fixed rule prepared both times in each condition. |
| 20 | Unseen geometry and compound disturbances | Rate learning versus tuned local buffering changed score by +0.04 (-0.93 to +1.15). It delivered +8.32 essential units on average. Muting candidates did not show a material advantage over the matched control. |

The largest absolute fuel ledger discrepancy was 3.64e-12 units.

## Reproduce

```bash
python -m proto_consciousness.transmitter_battery > transmitter-battery.json
python -m pytest tests/test_transmitter_battery.py -q
```

Use `--cases` followed by case numbers to rerun a subset. All twenty are the default. The archived [results](transmitter-battery-results.json.gz) use the default invocation.

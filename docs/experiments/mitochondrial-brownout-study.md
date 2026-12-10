# Mitochondrial brownouts on bioenergetic cells

The same simulated body faces a substrate shortage and a loss of working
mitochondrial capacity, the second in a different cell. The study now runs on
the membrane-potential model in [mitochondrial-bioenergetics.md](mitochondrial-bioenergetics.md).
One tick is one hour. The order of causes is counterbalanced, and severity and
noise draws are shared across all arms within each episode.

## What changed from the earlier run

| | Earlier model | Now |
| --- | --- | --- |
| Cell | Pools with a working-mass number and a `min()` | `MitoCell`: ψ, NADH, ROS, Ca²⁺, fission, gated fusion, mitophagy, biogenesis, permeability transition |
| Matched causes | Both set the same service deficit | Glucose delivery and chain damage are each solved on a fresh reference cell to give the drawn service level (0.51–0.68), then applied identically in every arm |
| Repair | Converts defective mass in place | Imports 0.43 units of healthy mitochondria from a donor depot (glial transfer), 3 ticks after ordering |
| Fusion | A paid, one-shot union chosen with exact knowledge of the gain | Constitutive. Controls are genotypes: Mfn knockout (no fusion), Drp1 knockout (no fission) |
| Sensing | Upstream inlet witness, paid load-test pulse | Same, plus the cell's own NADH redox state, read for free with noise σ = 0.04 |
| Capacity goal | Defended level = `0.76 + 0.55 × median(trace)`; transplant arms made identical calls | A slow stress memory inside each cell lowers the load fraction it defends. Body history and memory history are crossed 2 × 2 |

Second-window score is unchanged: essential service plus 0.25 × optional
work, less 0.40 per fuel unit drawn from the depot and 0.25 per unit of donor
material. Bootstrap intervals resample whole held-out seeds.

## Reference run

Three pools per cell, 36 development seeds, held-out seeds 30000–30015:
288 paired two-brownout trials and 144 sham trials per learned arm. About
47 minutes on one core.

**Gate.** Passed. The oracle beats the strongest fixed policy (always repair)
by +0.921 (+0.839 to +1.003). The right action beats the wrong one by
+1.842 (+1.678 to +2.006) for substrate brownouts and +5.464 (+4.070 to
+6.825) for capacity brownouts.

| Contrast on the second brownout | Earlier model | Now (95% interval) |
| --- | ---: | ---: |
| Oracle vs. strongest fixed policy | +0.754 | +0.921 (+0.839 to +1.003) |
| Learned vs. reactive (always probes) | +0.352 | +0.992 (+0.184 to +1.863) |
| Learned vs. no probe | +0.095 | +0.017 (−0.034 to +0.089) |
| Learned vs. frozen forecast | 0.000 | 0.000 |
| Fusion: wild type vs. Mfn knockout | +0.030 | −0.283 (−0.551 to −0.061) |
| Fission: wild type vs. Drp1 knockout | — | −0.285 (−0.553 to −0.063) |
| Learned with redox vs. learned with pulse | — | +0.664 (+0.537 to +0.772) |
| Redox rule vs. reactive pulse rule | — | +1.376 (+0.627 to +2.275) |

| Arm | Second score | Both repairs right | Probed | Cell died (second window) |
| --- | ---: | ---: | ---: | ---: |
| oracle | 17.372 | 100% | 0% | 6.2% |
| redox_rule | 17.372 | 100% | 0% | 6.2% |
| learned_redox | 17.652 | 85.4% | 0% | 2.1% |
| drp1_knockout | 17.273 | 17.4% | 9.7% | 0% |
| mfn_knockout | 17.271 | 17.4% | 9.7% | 0% |
| learned | 16.988 | 17.4% | 9.7% | 2.1% |
| no_probe | 16.971 | 16.0% | 0% | 2.1% |
| fixed_repair | 16.451 | 0% | 0% | 6.2% |
| reactive | 15.996 | 96.9% | 100% | 18.8% |
| fixed_redirect | 14.640 | 0% | 0% | 31.2% |
| wait | 13.923 | 0% | 0% | 31.2% |

No distance-and-lead bin passed the protection contrast (six of nine before).
The learned arm made paid early commitments in all 144 sham trials; the redox
arm in 126 (87.5%). The earlier model gave 126 of 144.

All ledgers closed: fuel 5.3 × 10⁻¹⁴, donor 3.3 × 10⁻¹⁶, organelle mass
1.1 × 10⁻¹⁵.

## What the new physiology shows

**There is now a point of no return.** An unrepaired capacity brownout kills
the cell in 62% of cases. Damaged mitochondria depolarize below the PINK1
gate, get tagged and removed, the deficit deepens, Ca²⁺ overloads, and the
permeability transition opens. Even the oracle, which orders repair at the
first alarm, loses 6% of cells because the imported mitochondria arrive three
hours later. Substrate brownouts killed no cells in any arm. Two differences
are the likely reasons: they end after nine ticks while chain damage
persists, and with NADH oxidized their ROS stays near zero, so the
ROS-sensitized pore threshold is not reached (not separately tested). The
reactive arm diagnoses correctly 97% of the time, but its one-tick probe delay
costs 38% of capacity-brownout cells.

**The learned policy turned into insurance.** Because capacity brownouts are
lethal, the forecast learned that repairing early on almost any upstream
warning beats waiting (development value 19.15 for early repair vs 17.57 for
waiting on an ordinary-inlet report). It repairs pre-emptively in two-thirds
of real trials and in every sham, and it matches the right action to the
second cause only 17% of the time. It still beats the reactive arm (+0.99)
because it rarely loses a cell. This is the forecast responding to the
stakes, not a fault in the learner, but it means the light-cone contrast now
measures insurance rather than reach: no bin passes.

**Quality control can hurt during a crisis.** Both knockouts beat wild type
by about 0.28 and lost no cells. A plausible reading, not separately tested:
without fission there are no small fragments for mitophagy to engulf, and
without fusion the damaged material is not pooled with the rest of the
network, so in both cases damaged-but-working mitochondria are spared while
repair is in transit.
The battery shows the other side of the trade: over weeks, the same machinery
purifies mutant mtDNA and fusion restores 21% of capacity. Removing damaged
mitochondria is the right long-term move and the wrong move during an acute
energy crisis.

**Redox sensing makes diagnosis nearly free.** At a matched ATP shortfall, a
fuel shortage leaves NADH oxidized and a damaged chain leaves it reduced (in
the battery: 0.19 vs 0.84 against a 0.70 baseline). With σ = 0.04 noise, the
simple redox rule matches the oracle exactly, and the learned redox arm beats
the oracle slightly (17.65 vs 17.37), likely because it sometimes repairs
before the alarm. The separation is wide enough that this version of the task no longer
tests inference under ambiguity; raising the sensor noise or adding mixed
causes would restore that.

**Redox sensing does not fix premature commitments.** Sham commitments are
early actions on the upstream witness, taken before any local signal exists.
Local sensing cannot help there.

**The forecast still never changes after one encounter.** Learned and frozen
are identical, as before.

## Capacity memory

Each held-out seed trains two cells for eight ten-day cycles of mild (25–40%)
or severe (55–70%) chain damage. Each hit is left unrepaired for a day, then
0.15 units of healthy mitochondria are imported. Severe histories end with a
stress memory of 0.192 on average, mild ones with 0.031. Every combination of
body (mild or severe history) and memory (mild, severe or erased) then spends
three weeks on a tighter inlet. The defended reserve is mitochondrial ATP
capacity over resting demand.

| Body \ memory | Mild | Severe | Erased |
| --- | ---: | ---: | ---: |
| Mild history | 1.944 | 2.035 | 1.924 |
| Severe history | 2.106 | 2.183 | 2.089 |

| Effect (mean over the other factor) | Reserve | Mass | Fuel burned in 3 weeks |
| --- | ---: | ---: | ---: |
| Severe vs. mild **memory** | +0.084 (+0.078 to +0.090) | +0.30 | +3.4 |
| Severe vs. mild **body** | +0.155 (+0.149 to +0.162) | +1.23 | +33.4 |
| Severe body, own memory vs. erased | +0.093 (+0.089 to +0.098) | +0.42 | +6.4 |

The transplanted memory moves the defended reserve in either body, and the
body history moves it independently and by more. Unlike the earlier design,
this test could have failed: with weaker memory learning the trace effect was
indistinguishable from zero, and the body carried all of the history. The
cost of a larger reserve appears as fuel burned (more mitochondria leak more
protons), not as displaced optional work, which stayed fully served at this
inlet. Damaged cells also build extra mitochondrial mass, as seen in
mitochondrial disease (ragged-red fibers).

The memory mechanism is a hypothesis, and its strength (`memory_learn`) is
arbitrary. The size of the trace effect scales with it.

## Review fixes

The numbers above come from the run after two review fixes on PR #27 (see
[mitochondrial-bioenergetics.md](mitochondrial-bioenergetics.md)): the
quality-control potential no longer double-counts glycolysis, and glycolysis
shares the glucose budget inside the solve. The PINK1 gate moved from 116 to
105 mV as a result. Before those fixes, unrepaired capacity brownouts killed
44% of cells, the learned arm matched causes 80% of the time, sham
commitments were 126 of 144, four light-cone bins passed, and the knockouts
were within ±0.03 of wild type.

## Reproduce

```bash
python -m proto_consciousness.mitochondrial_brownout_study --seeds 16
python -m proto_consciousness.mitochondrial_brownout_study --seeds 16 --format json
python -m pytest tests/test_mitochondrial_brownout_study.py -q
```

Full output: `mitochondrial-brownout-results.json.gz`. The earlier model's
code and results are in git history at commit `87134a5`.

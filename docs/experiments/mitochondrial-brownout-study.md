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
+1.842 (+1.678 to +2.006) for substrate brownouts and +5.679 (+4.582 to
+6.827) for capacity brownouts.

| Contrast on the second brownout | Earlier | Now (95% interval) |
| --- | ---: | ---: |
| Oracle vs. strongest fixed policy | +0.754 | +0.921 (+0.839 to +1.003) |
| Learned vs. reactive (always probes) | +0.352 | +0.463 (−0.093 to +1.148) |
| Learned vs. no probe | +0.095 | +0.049 (−0.174 to +0.329) |
| Learned vs. frozen forecast | 0.000 | 0.000 |
| Fusion: wild type vs. Mfn knockout | +0.030 | +0.014 (+0.011 to +0.016) |
| Fission: wild type vs. Drp1 knockout | — | −0.032 (−0.090 to −0.002) |
| Learned with redox vs. learned with pulse | — | +0.313 (+0.237 to +0.396) |
| Redox rule vs. reactive pulse rule | — | +0.984 (+0.439 to +1.783) |

| Arm | Second score | Both repairs right | Probed | Cell died (second window) |
| --- | ---: | ---: | ---: | ---: |
| oracle | 18.143 | 100% | 0% | 0% |
| redox_rule | 18.143 | 100% | 0% | 0% |
| learned_redox | 17.934 | 85.4% | 0% | 0% |
| drp1_knockout | 17.653 | 80.2% | 50% | 0.3% |
| learned | 17.621 | 80.2% | 50% | 0.7% |
| mfn_knockout | 17.607 | 80.2% | 50% | 0.7% |
| no_probe | 17.572 | 63.9% | 0% | 0% |
| fixed_repair | 17.222 | 0% | 0% | 0% |
| reactive | 17.158 | 96.9% | 100% | 6.2% |
| fixed_redirect | 15.303 | 0% | 0% | 21.9% |
| wait | 14.631 | 0% | 0% | 21.9% |

Four of nine distance-and-lead bins passed the protection contrast (six
before). The learned arm made paid early commitments in 126 of 144 sham
trials (87.5%), the same as before, and the redox arm did the same.

All ledgers closed: fuel 5.3 × 10⁻¹⁴, donor 3.3 × 10⁻¹⁶, organelle mass
1.2 × 10⁻¹⁵.

## What the new physiology shows

**There is now a point of no return.** An unrepaired capacity brownout kills
the cell in 44% of cases. Damaged mitochondria depolarize, PINK1 tags them,
mitophagy removes them, the deficit deepens, Ca²⁺ overloads, and the
permeability transition opens. Substrate brownouts killed no cells. Two
differences are the likely reasons: they end after nine ticks while chain
damage persists, and with NADH oxidized their ROS stays near zero, so the
ROS-sensitized pore threshold is not reached (not separately tested). The
reactive arm diagnoses
correctly 97% of the time, but its one-tick probe delay still costs 12.5% of
capacity-brownout cells. The earlier model had no deaths, so speed mattered
less.

**Redox sensing makes diagnosis nearly free.** At a matched ATP shortfall, a
fuel shortage leaves NADH oxidized and a damaged chain leaves it reduced (in
the battery: 0.19 vs 0.84 against a 0.70 baseline). With σ = 0.04 noise, the
simple redox rule matches the oracle exactly. That is realistic in direction,
since cells do sense NAD⁺/NADH and AMP/ATP directly. But the separation is
wide enough that this version of the task no longer tests inference under
ambiguity. Raising the sensor noise or adding mixed causes would restore that.

**Redox sensing does not fix premature commitments.** Sham commitments are
early actions on the upstream witness, taken before any local signal exists.
Local sensing cannot help there. The fix has to come from the early-action
rule or the witness, not from the cell.

**Fusion and fission matter little in this task.** The insult is uniform
across the network, so there is no heterogeneity for fusion to complement.
The Drp1 knockout does slightly better, plausibly because without fission
the damaged network is not cut into small tagged fragments and eaten during
the crisis. Fusion's real effects show in the battery (+21% capacity from
complementation, purifying selection), not here.

**The forecast still never changes after one encounter.** Learned and frozen
are identical. One extra sample cannot move the mean of 36 development
encounters enough to flip the best action, as before.

## Capacity memory

Each held-out seed trains two cells for eight ten-day cycles of mild (25–40%)
or severe (55–70%) chain damage. Each hit is left unrepaired for a day, then
0.15 units of healthy mitochondria are imported. Severe histories end with a
stress memory of 0.252 on average, mild ones with 0.031. Every combination of
body (mild or severe history) and memory (mild, severe or erased) then spends
three weeks on a tighter inlet. The defended reserve is mitochondrial ATP
capacity over resting demand.

| Body \ memory | Mild | Severe | Erased |
| --- | ---: | ---: | ---: |
| Mild history | 1.944 | 2.065 | 1.924 |
| Severe history | 2.076 | 2.181 | 2.059 |

| Effect (mean over the other factor) | Reserve | Mass | Fuel burned in 3 weeks |
| --- | ---: | ---: | ---: |
| Severe vs. mild **memory** | +0.113 (+0.106 to +0.121) | +0.39 | +4.5 |
| Severe vs. mild **body** | +0.124 (+0.114 to +0.133) | +0.86 | +22.7 |
| Severe body, own memory vs. erased | +0.122 (+0.116 to +0.129) | +0.50 | +7.5 |

The transplanted memory moves the defended reserve in either body, and the
body history moves it independently. Unlike the earlier design, this test
could have failed: with weaker memory learning the trace effect was
indistinguishable from zero, and the body carried all of the history. The
cost of a larger reserve appears as fuel burned (more mitochondria leak more
protons), not as displaced optional work, which stayed fully served at this
inlet. Damaged cells also build extra mitochondrial mass, as seen in
mitochondrial disease (ragged-red fibers).

The memory mechanism is a hypothesis, and its strength (`memory_learn`) is
arbitrary. The size of the trace effect scales with it.

## Reproduce

```bash
python -m proto_consciousness.mitochondrial_brownout_study --seeds 16
python -m proto_consciousness.mitochondrial_brownout_study --seeds 16 --format json
python -m pytest tests/test_mitochondrial_brownout_study.py -q
```

Full output: `mitochondrial-brownout-results.json.gz`. The earlier model's
code and results are in git history at commit `87134a5`.

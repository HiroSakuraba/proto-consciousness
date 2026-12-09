# Evolution of fuel-funded carrier rules

This study evolves some of the rules that let a simulated tissue acquire
and sustain a reserve target. Each newborn tissue starts with zero carrier
signal and the same 0.50-unit reserve floor. Its genome controls the
size of a shortage that can trigger a write, how strongly a shortage
changes the trace, how much it buffers above that observation, how strongly
carriers renew each other, and when and how quickly sustained quiet supply
reduces the trace. The defended reserve develops inside each episode.

Renewal uses available reserve or inlet surplus. Stronger renewal costs
more per powered tick, and an eligible write carries an additional charge.
Without paid renewal, each carrier loses 4% of its signal per tick. The
median across three carriers shapes fuel allocation. In turn, that fuel
makes continued renewal possible. The reserve floor, substrate dynamics,
and heritable parameter bounds are supplied by the simulation design.

## Selection and holdout comparison

Six lineages each start from a sampled founder. For 18 generations, each
lineage evaluates five mutated offspring and retains the best scoring
candidate from those offspring and the current parent. A paired drift
control starts from the same founder, uses the same mutation draws and
evaluation budget, and chooses a candidate randomly. Selection uses net
service, including essential work, optional work, energy expenses and
terminal reserve credit, across eight training schedules. Scoring gives
selection no preferred reserve value or transplant criterion.

Holdout fitness uses 24 different seeds across both supply profiles from
the [risk-revision study](reserve-risk.md). The comparisons use independent
holdout schedules from the same two profile families. The three reference
controllers are the hand-designed risk reviser, the previously tuned
64-tick reactive controller, and the 3.20-unit fixed reserve. Paired
intervals resample whole environment seeds and keep profiles and
lineages together. They describe performance across held-out environments
for this panel of six evolved controllers.

| Controller | Mean net service | Essential shortfall | Carrier and write costs |
| --- | ---: | ---: | ---: |
| Founders | 108.673 | 2.948 | 0.524 |
| Unselected drift | 107.009 | 5.212 | 0.334 |
| Hand-designed revision | 108.355 | 2.549 | 1.097 |
| Selected rules | 109.861 | 1.870 | 0.256 |
| Tuned reactive | 110.520 | 1.447 | 0.000 |
| Fixed reserve | 111.706 | 0.022 | 0.000 |

Every selected lineage gained over its own founder on held-out
environments. Mean net gains were **1.189** over founders, **2.852** over
drift, and **1.506** over hand-designed revision (paired 95% interval
1.385 to 1.631 for the last comparison). Selected rules used stronger
shortage writes and less expensive renewal on average. All six reached
the maximum allowed shortage margin of 1.95. This establishes a preference
within the searched range and leaves the optimum beyond that boundary
unmeasured. Reactive and fixed controllers still earned more net service.

## State intervention after selection

Each selected genome runs through the original steady and interrupted
acquisition histories and a 28-tick washout. Matched test copies start
above and below their possible target ranges and receive identical fuel.
The quiet-time counter starts at 28 in every test copy. The swap transfers
only the three carrier values. The renewal-blocked arm pays the same
renewal charge while leaving the carriers to decay.

The table gives the interrupted-history minus steady-history difference
after each intervention. The reserve measures fuel held by the body.
The target measures the control value that governs storage and release.

| Intervention | Target gap, first 12 ticks | Physical reserve gap, first 12 ticks | Physical reserve gap, last 12 ticks |
| --- | ---: | ---: | ---: |
| Intact | +0.474 | +0.208 | +0.073 |
| Swap carrier states | −0.474 | −0.208 | −0.073 |
| Erase one carrier | +0.474 | +0.208 | +0.073 |
| Erase all carriers | 0.000 | 0.000 | 0.000 |
| Block renewal | +0.439 | +0.186 | +0.042 |

The evolved tissue still regulates fuel in response to a transplanted
memory after the history that created it has ended. The gap fades under
quiet conditions. The single-carrier intervention separately tests a
damaged copy. The unchanged early readout follows from the median of the
two remaining carriers, while paid renewal rewrites the disrupted copy.
After 12 ticks, the erased carrier differed from the median by an average
of **0.57%** of its original gap. The archive records that fraction for
each seed and lineage.

```bash
set -o pipefail
python -m proto_consciousness.evolved_goal_study --lineages 6 --generations 18 --seeds 24 --start 2900 \
  | gzip -n -9 > docs/experiments/evolved-goals-results.json.gz
```

The [archive](evolved-goals-results.json.gz) contains all selected and
drifting lineages, 1,008 holdout fitness runs, and 144 matched sets of
transplant challenges. The largest energy-ledger discrepancy was below
`3e-14` fuel units.

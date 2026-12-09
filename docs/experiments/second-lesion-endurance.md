# Second-lesion endurance

The fixed bridge won among the blind controllers in the first 40 ticks.
It lost its lead when the same episodes continued through bridge retirement.
At 160 ticks, the highest mean net service came from a controller that
started with the fixed bridge and switched to detouring when fuel receipts
stopped.

## Matched continuation

Replay the 48 scenario seeds, three corridor lengths and two backup
conditions from the original experiment. Extend each episode to 160 ticks
after the second lesion and score its first 40, 80, and 160 ticks. Keep
the original depot fuel, optional-work allocation, bridge endpoint reserves,
and controller settings. The original availability and recovery deadlines
still apply to the first 40 ticks. This is a continuation of the original
cohort. The intervals resample paired seeds, with both backup conditions
and all three corridor lengths kept together.

The added **bridge then detour** control scouts and uses a bridge exactly
as the fixed-bridge arm does. After it has received fuel and then misses
a receipt, it issues the ordinary paid detour request. It uses local
receipts and the same action costs. Every original trajectory is reproduced
tick for tick through tick 40, including probe outcomes and expenditures.
The added control also reproduces the fixed bridge through that point.

## Net service and recovery

Values are mean cumulative net service per episode. The last two columns
show where the differences accumulate. Each controller has 288 paired
episodes across 48 independent seeds.

| Controller | By tick 40 | By tick 80 | By tick 160 | Ticks 41–80 | Ticks 81–160 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed bridge | 9.832 | 15.388 | 15.388 | 5.556 | 0.000 |
| Frozen detour | 7.238 | 18.374 | 19.023 | 11.136 | 0.649 |
| Adaptive timer | 8.784 | 18.237 | 19.878 | 9.453 | 1.640 |
| Paid inspection | 9.359 | 18.445 | 20.224 | 9.086 | 1.778 |
| Calibrated reactive | 9.486 | 17.916 | 20.324 | 8.429 | 2.409 |
| Bridge then detour | 9.832 | 18.364 | 21.246 | 8.532 | 2.882 |
| Cause-informed choices from the 40-tick study | 10.160 | 18.592 | 18.592 | 8.432 | 0.000 |

The fixed bridge retired at **tick 58** in all 288 episodes. Its endpoint
maintenance reserve was exhausted, while the depot still held **7.526**
fuel units on average. Fixed bridge delivered no essential service after
retirement. The fallback controller achieved sustained detour service in
all 288 episodes, beginning at tick **72.5** on average. It gained **5.858**
net units over fixed bridge by tick 160 (95% interval 5.783 to 5.929).

With the backup cut, the adaptive timer and paid inspection both resumed
sustained detour service after bridge retirement in all 144 episodes.
Their mean onset was tick 87.0 and 84.2, respectively. The adaptive timer
trailed bridge then detour by **1.369** net units at tick 160 (95% interval
1.277 to 1.460). The 40-tick cause-informed control retains its original
choices and provides a reference for how the scoring horizon changes the
tradeoff.

## What failed late

In all 144 adaptive-timer episodes with the backup open, the body delivered
fuel through the short detour until the depot ran dry. It treated the resulting
missed receipt as a transport failure and built a bridge using its remaining
endpoint reserves. Those bridges had no fuel to carry. The late construction
and upkeep reduced cumulative net service by **1.028** units between ticks
80 and 160 in those episodes. The paid-inspection arm commissioned 124
bridges after depot depletion. A continuity reading can reveal a broken
contact while leaving the depot's fuel level unresolved.

The 160-tick horizon exposes both the repair-mode lock-in and the wasted
late construction. Depot fuel was exhausted by tick 100 in every trial
that kept drawing from it, and the final fuel in transit served work by
tick 117. Fixed bridge retained stranded fuel after its endpoint reserve
ran out. The late scores describe how the controllers manage a finite
budget through retirement and depletion.

## Reproduction

```bash
set -o pipefail
python -m proto_consciousness.second_lesion_endurance docs/experiments/second-lesion-results.json.gz \
  | gzip -n -9 > docs/experiments/second-lesion-endurance-results.json.gz
```

The archive contains all 2,880 episode summaries, reserve and retirement
events, and 120 per-tick traces spanning both short-corridor lengths. The
largest energy-ledger error was below `1e-12` units.

[Compressed endurance results](second-lesion-endurance-results.json.gz)

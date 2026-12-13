# One body, two hidden causes, two viable repairs

A shared artificial body loses a primary conduit, restores service, and
then loses the primary conduit in its other region. This assay tests
whether a paid sensor reading can change which repair is worth buying.
It uses 12 to 14 simulated units and two reversible lesions. Each lesion
is scored for 24 ticks. The archive records the longest service shortfall
in each phase, which measures workload delivery separately from the
design document's urgency indicator.

## Physical setup

The two regions have their own demand sites, supply depots, and detour
chains. They share a reserve depot and finite substrate. An external
shortage weakens the local inlet and feeder. An internal brownout spends
the same amount at the demand site without weakening the feeder. In
matched worlds the local reserve and delivered work are identical at the
first diagnostic decision, including after a matched first-lesion
history. Development seeds fit a noisy inlet reading and the net value of
each repair at each possible actuation delay.

Both repairs are physically available after a cut:

- Activate a longer detour fed by the regional depot. Fuel crosses at
  most one link per tick and loses a little energy at each hop.
- Scout and commission a short bridge to the independent shared depot.
  The bridge requires paid approval from both ends, construction time
  and ongoing upkeep. Each region's repair reserve is funded at the
  start of the episode.

The normal conduit in the first region is restored when the lesion
moves. Fuel reserves, any installed bridge, and the body clock carry
forward. The four cause sequences are balanced, so neither clock phase
nor a changed region identifies the new cause. Development and holdout
layouts differ in how detour lengths are paired across regions.

## Controls

The cause-informed policy can use the true cause. It pays the same
fees, uses the same actuator and physical transfer dynamics, and chooses
from the same two repairs. Before testing a diagnostic policy, both
routes must carry fuel and sustain at least 65% of demand in the final
six ticks on matched forks of the body. The cause-informed policy must
also beat the best development-fit fixed repair by at least 0.10 net
utility per lesion on average. The fixed policy can use the current
detour length.

The immediate timing allows commitment at the first observation. In the
startup timing, both repairs require one additional tick of startup.
The active policy buys a reading only when its calibrated expected value
exceeds the fee and any additional delay. The masked and late controls
pay the same fee and commit on the same clock. One cannot read the
answer and the other's answer arrives after commitment. The frozen
policy keeps its first repair type after the lesion moves. The
fresh-body control is aged to the same tick without the first lesion.

Net utility is work served minus diagnostics, scouting, construction,
upkeep, and forwarding losses. The ledger also accounts for the hidden
internal draw. Confidence intervals resample entire seeds with all four
cause sequences together.

```bash
PYTHONPATH=src python -m proto_consciousness.paired_repair_study \
  --development 24 --seeds 48 --start 600
```

## Held-out results

Both timings passed qualification. The two routes carried fuel and met
the declared tail service floor in all 576 forced-route checks per
timing. The smallest tail service fraction was 68.2%. The 90% recovery
measure is stricter. A viable route may still fall short of that level.
The cause-informed policy gained 0.311 units per lesion over fixed
repair with immediate actuation and 0.267 with the startup tick.

| Comparison | Immediate | One-tick actuator startup |
| --- | ---: | ---: |
| Active minus fixed | 0.000 | +0.113 |
| Active minus masked | 0.000 | +0.139 |
| Active minus late | 0.000 | +0.139 |
| Active minus frozen after a changed cause | +0.262 | +0.615 |
| Active minus fresh after a changed cause | −0.085 | −0.088 |

The active policy bought zero reads when it could act immediately. With
the startup tick, it used 256 timely reads in 384 lesions. Its net gain
over fixed repair was 0.113 units per lesion (95% paired seed interval
0.069 to 0.157). It gained 0.139 units over both masked and late readings
(interval 0.095 to 0.185). On the 96 episodes where the cause changed,
the continuing active body matched both cause-informed repair choices
in 54 episodes. The fixed, masked, and late controls matched in 32
episodes each. The fixed policy sometimes changed routes because the
new region had a different geometry, so switch count alone would
overstate diagnostic adaptation.

The continuing body outperformed the frozen route choice after the
cause changed, while the fresh body had a 0.088-unit net advantage in
the startup condition. The continuing body paid 0.085 more in bridge
upkeep per second lesion in that comparison. The assay uses a localized external inlet shortage and self-induced
drain. Moving fronts, competing regional models, phase memory, and
learning the repair policy during deployment remain separate tests.

[Compressed held-out trial data](paired-repair.json.gz)

# Competing goals at a shared depot

Two regions share a 6.5-unit depot and a transfer port that can move
0.26 units per tick. One region maintains essential fuel service and
defends a learned reserve. The other maintains an operating bridge.
Each report costs 0.008 fuel units from the reporting region's signal
reserve. Requests take one tick to reach the allocator, and fuel takes
another tick to arrive. The bridge retires if its reserve cannot pay the
next upkeep bill. Its output is scored as service and its upkeep is
debited from the same conserved fuel ledger used for other costs.

The reserve region reports its reserve gap and its local inlet shortfall.
The bridge region reports the fuel it lacks for six ticks of upkeep. It
also reports how much it needs to reach a four-tick upkeep floor. Raw
priority puts the larger reported deficit first. Protected priority funds
the reported floor first and applies raw priority to the residual demand.
The other controllers split the port equally or always favor one region.
They receive the same types of reports and pay the same unit prices.

## Intervention and result

The two memory donors had previously received equal amounts of fuel with
steady or interrupted timing. Their carrier traces enter physically
matched bodies. Only the reserve region's carrier state differs. Initial
reserves, fuel, communication, and the bridge controller are matched.
Forty-tick episodes cover three timing and bridge-reserve profiles, using
48 scenario seeds and both donor histories for each allocator. Intervals
resample seeds with all profiles and donor states kept together.

| Allocator | Essential service in the reserve region | Bridge survived | Mean net utility |
| --- | ---: | ---: | ---: |
| Raw priority | 12.810 | 0/288 | 13.799 |
| Protected priority | 12.114 | 288/288 | 19.220 |
| Equal split | 12.292 | 108/288 | 17.378 |
| Bridge first | 11.963 | 288/288 | 19.094 |
| Reserve first | 12.810 | 0/288 | 13.800 |

With protected priority, the interrupted-history trace shifted an extra
**0.400** units to the reserve region in the first six ticks (paired 95%
interval 0.393 to 0.407), and reduced that period's bridge allocation by
**0.145** units. Those shifts occurred before the first external inlet
interruption. The bridge survived under both transplant states. Protected
priority gained **0.126** net units over bridge first (95% interval 0.122
to 0.130). Raw urgency gave the reserve region more essential service,
at the cost of bridge retirement. In this model, the local goals can
affect a shared allocation. The protection for irreversible bridge loss
comes from the allocator's designed upkeep floor.

```bash
set -o pipefail
python -m proto_consciousness.shared_goal_study --seeds 48 --start 2600 \
  | gzip -n -9 > docs/experiments/shared-goals-results.json.gz
```

[Trial data](shared-goals-results.json.gz) includes all matched summaries
and complete request, fuel receipt and allocation traces for one seed.

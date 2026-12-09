# Organism diagnostic stress test

The repeated-lesion runs showed why a controller needs more than a missed
fuel receipt. An empty depot, a cut route and an exhausted bridge can all
produce that same observation. This study gives the load a bounded record
of paid depot, contact and endpoint reports. It measures where that record
improves repair decisions and where the wait for corroboration hurts.

## Setup

The test reuses the 12–22-cell fuel network and runs 40 ticks after each
disturbance, using 32 seed clusters and three corridor lengths. The
12 conditions have 96 episodes per controller and 4,608 episodes total.
Each matched set starts from the same physical history. The body pays for
queries, fuel transport, scouting, construction and bridge maintenance.
Externally removed fuel and endpoint energy are tracked in the ledger.
Net service deducts control costs and deferred optional work.

- **Bridge fallback** starts a bridge after a missed receipt and can
  detour after a working bridge later stops delivering.
- **Continuity** requests a detour and buys a contact reading. A closed
  short route or an expired wait can trigger a bridge scout.
- **Latest reports** also buys a depot reading and a check of whether
  both endpoints can afford a new bridge. It uses the newest valid report
  of each kind.
- **Bounded record** uses the same sensors and request slots. It weighs
  fresh reports together, treats disagreements as unresolved, and retains
  a low-fuel veto after two distinct agreeing replies. Two fresh reports
  of sufficient fuel can reverse that veto. Records retain request ID,
  sample time and arrival time. The archive also records expected and
  actual fuel receipt times. Missing, stale and duplicated reports supply
  no additional evidence.

The full diagnostic arms incurred identical sensing charges on all
matched trials. Satiation suspends offered work for 16 ticks. The
anesthesia conditions suppress repair actions for six or twelve ticks
while the body continues to advance. They model an action gate. Channel
conditions impose loss, corrupted readings or a delayed duplicate on the
paid diagnostic channel. The retirement case drains one bridge endpoint
while depot fuel stays available.

## Results

Timely recovery begins by tick 15 of active demand and lasts at least eight
ticks at 90% service. Each deadline cell is out of 96 episodes. Net columns
are units per episode.

| Condition | Bridge fallback timely | Continuity timely | Latest timely | Record timely | Latest net | Record net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short detour intact | 96 | 96 | 96 | 96 | 10.935 | 10.935 |
| Severe injury | 96 | 96 | 93 | 84 | 9.012 | 8.938 |
| Low depot fuel | 0 | 0 | 0 | 0 | 0.766 | 0.766 |
| Empty depot | 0 | 0 | 0 | 0 | 0.051 | 0.748 |
| Bridge retirement | 0 | 96 | 96 | 96 | 12.059 | 12.059 |
| Satiation | 96 | 96 | 96 | 96 | 8.036 | 8.036 |
| Packet loss | 96 | 63 | 45 | 33 | 7.162 | 7.106 |
| Corrupted replies | 96 | 75 | 48 | 36 | 6.990 | 6.864 |
| Delayed duplicates | 96 | 90 | 81 | 81 | 8.856 | 8.856 |
| Light action suppression | 96 | 0 | 0 | 0 | 5.738 | 5.738 |
| Deep action suppression | 0 | 0 | 0 | 0 | 1.365 | 1.253 |
| Injury and low depot fuel | 0 | 0 | 0 | 0 | 0.471 | 0.686 |

The record reduced bridge builds in the empty-depot test from **96 to
12** against the matched latest-report controller. It gained **0.045**
net units per episode overall against that controller (paired 95% interval
0.021 to 0.071), while its timely count fell from 555 to 522. Continuity-only
earned the highest mean net service, **6.270** per episode, and recovered
on time in 612 episodes. Bridge fallback recovered on time in 672 episodes.
In the delayed-duplicate condition both full controllers rejected 558
stale or duplicated receipts. Satiation triggered zero scout requests.

## Fitness check

The candidate must improve mean net service over bridge fallback and match
its deadline count in every condition. The record gained **1.457** net units
per episode over fallback (paired interval 1.301 to 1.602). It failed the
deadline criterion in five conditions. The candidate therefore stays
experimental. The two-reply veto is a decision threshold. The fitness
check evaluates a controller change offline before any automatic policy
promotion. The main tradeoff is the time spent resolving uncertain evidence
when a recoverable failure needs a quick response.

```bash
set -o pipefail
python -m proto_consciousness.organism_diagnostic_study --seeds 32 --start 1600 \
  | gzip -n -9 > docs/experiments/organism-diagnostic-results.json.gz
```

[Trial data](organism-diagnostic-results.json.gz)

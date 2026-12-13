# Proto-consciousness reference simulator

A Python reference implementation of stages A–C from Benjamin Schulz,
*Proto-consciousness, revised (Revision 3)*. The design document is
[docs/proto-consciousness-rev3.html](docs/proto-consciousness-rev3.html).

The simulator is a discrete-tick organism made of units with an energy reserve
`E`, a heat load `T`, a memory (a posterior table plus a slower trace), and a
bounded modulatory state

```text
g = (channel weights w, plasticity η, planning depth H, policy temperature τ)
```

Stage A is one unit in a two-cause arena (an obstruction and a fatigued
actuator produce the same failed movement). Stage B is two complementary
probes on an 8-unit lattice, with communication cost and a residual monitor
for a cause the table was not given. Stage C adds delayed shortages, slow
regional states under both coupling rules, and mutable links, each runnable
on its own before the combined episode. Stage D treats the organism as a
target of inference: scripted probes teach a fault table, held-out trials
use it, and a correlated brownout is scored against abstention. Stages E–G
have interfaces only. Stage H and the welfare review are documentation.

## Run

```bash
python -m pip install -e ".[dev]"
pytest
python -m proto_consciousness
```

`pytest` runs the contract checks and the pass conditions. The runner prints
the pass-condition table. Episodes are deterministic given their seeds.
Requires Python 3.11+ and NumPy.

### Two-organism evidence sharing

Run the paired diagnostic experiment after installing the package.

```bash
python -m proto_consciousness.two_organisms
```

Two observers diagnose the same simulated incident with separate beliefs and
complementary probes. Every condition replays the same readings. The report
compares isolation, on-time and late delivery, and unrelated reports with or
without incident-ID checking. It shows correct diagnoses, wrong diagnoses,
abstentions, and how often both observers get the answer right. Use
`--seed` and `--cases-per-cause` to vary the sample.

### Three-organism relay

```bash
python -m proto_consciousness.three_organisms
```

This experiment moves one of the pair's four probes to a third organism at the
far end of a chain. It reuses the original readings to compare the direct pair
with the chain after one and two hops. Cutting a link tests whether either end
can still benefit from the other's observations. Replaying reports measures
the cost of duplicates while preserving their original observation IDs. A
separate condition gives the third organism one fresh reading under the same
probe model. The output reports accuracy, wrong diagnoses, abstentions, and
observation transmissions per incident. Communication is counted as traffic
in this experiment, which uses the Stage D diagnostic model.

### Regional relays at 128 nodes

```bash
python -m proto_consciousness.regional_relay
```

Four layouts use the same 128 diagnostic nodes and 256 links. The two sources
are in separate regions at least three regions away from the decision site.
Every layout gets the same four noisy probe results, eight ticks, and at most
24 report transmissions across links per incident. The three shortcut layouts
have the same local links and region-to-region links. They vary in how many
nodes carry those shortcuts. The experiment also removes the same site in each
layout and reports results for incidents involving its region.

Reports follow precomputed shortest paths after either topology is selected.
The budget covers forwarding over those paths. Route discovery, detecting
failures, and physiology are outside this diagnostic relay benchmark. Set
`--deadline`, `--budget`, `--failed-region`, and `--seed` to check sensitivity.

### Adaptive links and relay roles

```bash
python -m proto_consciousness.adaptive_study --size 32 --seed 20261208
python -m proto_consciousness.adaptive_study --size 512 --seed 20261209 --json
```

The diagnostic study supports 32, 128, 256, and 512 nodes. Every adaptive
network starts from a ring. Endpoints can trial a shortcut after separate
acknowledged incidents give them referrals through the same neighbor. Both
endpoints must be able to afford the wire. There is no preferred degree or
assigned relay role. Measure relay load by acknowledged traffic forwarded on
held-out calibration incidents. Run three maintenance prices with the seed
links first protected and then eligible for expiry.

Charge wire length at installation, reserve that wire at each endpoint, and
charge length-dependent upkeep every training epoch. Report the construction,
maintenance, and handshake totals separately. A quiet link that falls short
of its upkeep for two epochs expires. Training includes mixed-distance
incidents and real return acknowledgments. A shortcut handshake takes four
link transmissions through the introducer. In evaluation all layouts use the
same neighbor-only routing, hop and distance-cost budgets, twelve-tick decision
deadline, and eight-tick acknowledgment window. Failed sends are charged and
take two ticks to time out. Each sender learns about its own failed next hop.
Detours and backtracking consume the same budget as other transmissions.

Held-out workloads move the decision sites and put more weight on distant
sources. Separate failure conditions remove a common random node or each
layout's busiest relay. The shifted, healthy and failure conditions share
incidents whose endpoints survive every removal. The fixed control is the
two-relay layout from the regional-relay experiment at 128, with the same
regional pattern at other sizes. Random controls preserve surviving seed
links, shortcut lengths and counts, and the endpoint wire allowance.

`--json` includes correct and wrong calls, complete evidence delivery, wire
cost, control traffic, isolates, and per-report repair ticks. Repair time is
measured from the first failed send to timely delivery, with unrecovered
reports counted separately. The reported Pareto set compares shifted accuracy,
worst-case fault accuracy, wrong calls, wire, and transmission cost. A cheap
layout can be nondominated even with poor service. This experiment uses
diagnostic routing and leaves the Stage G growth and welfare review separate.

#### Link mutation options

```bash
python -m proto_consciousness.adaptive_study --mutation-options --size 512 --seed 20261208 --json
```

This suite holds the upkeep rate at 0.20. It compares the original rule,
scouting, guarded retirement, and both together, with seed expiry enabled and
disabled. Each learned graph still has a cost-matched random control.

- **Scouting** samples a physically reachable peer without requiring a
  successful route to them. A beacon and reply are charged even if the peer
  declines the link. A successful scout opens an ordinary provisional link
  subject to the same endpoint allowance and upkeep as other shortcuts.
- **Guarded retirement** removes a quiet link only after an acknowledged test
  report makes a short round trip over an alternative route. Each test uses
  the topology left by the preceding retirement. An unproven removal waits.
  The audit does not credit the link for ordinary diagnostic traffic.
- **Route memory** uses only next hops confirmed by return acknowledgments.
  Each node stores up to 16 destinations, and entries expire after 32
  incidents without a refresh. For the route-memory comparison, the wiring
  and relay-failure site are copied from the no-memory condition.

Scouting, audits, and referral handshakes share a training allowance of two
control hops per node per epoch, in addition to the already matched training
incidents. The report records beacon and audit hop counts and distance costs.
Comparison at the deadline continues to use the same diagnostic probe table,
per-incident forwarding limits, and matched held-out incidents.

### Two-region embodied inference

```bash
python -m proto_consciousness.embodied_study --seeds 20 --pairs 96 --epochs 8 > ramstead-32-results.json
```

Thirty-two nodes share two regional energy reserves. Every incident starts with
the same failed movement. An obstruction, weak actuator, or failed drive link
can cause it. The controller can test the actuator, ping the drive link, or
send a paid request for an external reading. The report needs a paid return
route as well. Probes and maintenance draw from the reserves that pay for the
repair. A matching repair must restore motion by tick 16. Both reserves are
tracked through tick 20. An unrecovered trial contributes 21 to the reported
mean recovery time.

Training uses scripted fault injections with known causes, paid probes, and
the adaptive routing rule. Calibration only learns from delivered readings.
Scouting and link development have the separate training allowance described
above. The held-out suite moves demand to the other region and repeats it with
the same heavily used training relay removed in every layout. Each incident is
paired at the same current reserve and with the same probe draws, with higher
or lower energy inflow. Link upkeep also affects the sensed trend. Controls
reset links to the seed ring, randomize
the mature wires at exactly matched length and link count, reset the learned
likelihoods to a weak prior, clamp the forecast's trend, combine both resets,
or halve mature link upkeep. A distant read comes from the other region at a
ring distance of at least eight sites.

In the 20-seed run, after shifting demand, the mature body obtained 49.3% of
distant readings and the seed ring obtained 0%. The wire-matched random body
obtained 50.9%. Correct diagnoses were 73.7%, 69.4%, and 72.7%, respectively.
The seed ring with weak likelihoods reached 74.6% correct while obtaining 0.8%
of distant readings. This workload admits effective local diagnosis. The
mature body spent 5.70 ticks per trial below the affected region's reserve
alarm. Halving the same links' upkeep reduced this to 2.43 ticks.

The regions and known causes are scaffolded. This benchmark measures paid
evidence acquisition and repair under a reserve constraint. Testing whether
regions maintain their own boundaries requires local transfer, activation,
and repair rules and separate boundary interventions.

The [pooled-body results](docs/experiments/ramstead-32-results.json.gz) include
the per-seed summaries and all diagnostic conditions from that run.

#### Local tissue and advance-warning experiment

```bash
python -m proto_consciousness.tissue_study --seeds 20 --pairs 96 --epochs 8 --cue-cases 12 > ramstead-local-tissue-results.json
```

The local body starts with the same 48 units of reserve as the pooled control.
Sensing and repair sites start with larger local stores funded within those
reserves. The remaining tissue can offer energy to an adjacent cell on the
same side of the candidate boundary. A donor locks its contribution above a
reserve floor, pays for the transfer, and delivers it one tick later. The
energy ledger includes stock in transit and environmental uptake.

The backbone stays available. Mature shortcuts can sleep, with 12% standby
upkeep. Waking costs energy at both ends and takes a tick. A blocked sender
tries a different neighbor after repeated power refusals. Each endpoint pays a
share of a working hop. The diagnostic policy can pay to steer the distant
observer into a more informative view for a short time. It estimates both the
value of the possible reading and the local energy left after acting. A site
with a diagnosis can conserve and wait for local energy to fund a repair.

The diagnostic sweep reuses the same incidents and per-probe draws across
paired controls. It compares the prior pooled body with the local body, the
local body with awake shortcuts, sharing disabled, the view held fixed, or
the reserve trend clamped, plus the ring and wire-matched random layouts.
The graphs and the original probe calibration are acquired with the previous
training protocol. This isolates the switch in physiology at evaluation time.

The advance-warning test places the cue across the region boundary, with
distance and available lead time independently set to 4, 8, or 12. A
recipient can conserve, open its intake, and request extra local energy before
the scheduled load. The outcome requires serving the load while staying above
its local reserve floor. Controls include the same packet with preparation
disabled, withholding the cue, clamping all cross-boundary traffic, removing
the strongest training relay, and replacing eight ordinary nodes at tick two.
Sham cues measure wasted preparation. The boundary remains a candidate
partition given by the arena. The clamp tests causal mediation by that
interface, and the turnover tests whether usable gateways persist or reroute.

In the 20-seed rerun after moving demand, the pooled body diagnosed 73.7%
correctly and restored motion in 73.7% of trials. The local body diagnosed
50.5% correctly and restored motion in 28.9%. Within the local body, sleeping
shortcuts cut average upkeep from 38.95 to 10.33 energy units and improved
restoration from 20.3% to 28.9%. Sensor steering yielded a reading in 1.1% of
trials, with essentially the same restoration rate as the fixed-view arm.

Advance warning plus preparation kept the site above its reserve floor in
20.6% of true-load trials, compared with 0% when preparation was disabled.
At 12 ticks of lead time, protection was 91.7%, 42.8%, and 12.8% at distances
4, 8, and 12. Warning traffic spent local energy. Across the full sweep,
no-cue sites always served the imposed load but ended below the floor, while
some warned sites could not serve the whole load. With the boundary clamped,
the recipient's pre-load reserve matched the no-cue control in all 2,160
paired true and sham cases.

The [local-tissue results](docs/experiments/ramstead-local-tissue-results.json.gz)
include the per-seed summaries and the distance-by-lead-time results.

#### Vesicle-inspired packets between unlinked bodies

```bash
python -m proto_consciousness.tissue_study --vesicles --seeds 20 --pairs 96 --epochs 8 --cue-cases 12 > ramstead-vesicle-results.json
```

The optional channel lets two bodies exchange a small envelope through the
shared medium without a wire between the endpoints. An envelope can hold a
typed signal, existing reserve energy, or both. A body can release one every
three ticks. The sender pays shell cost and escrows the cargo. Distance adds
delay and lowers encounter probability. The recipient can refuse uptake or pay
to unpack the envelope. In-flight cargo stays in the energy ledger. Loss,
expiry, refusal, and unusable cargo dissipate it. A warning is sent once when
the cue appears. A remote diagnosis needs two releases for request and reply.
The default packet lives for nine ticks. Packing costs 0.10 energy plus 0.012
per distance unit, and uptake costs 0.12. Up to 80% of the cargo enters the
recipient's reserve, subject to capacity. The model aims an envelope at a
particular recipient and samples an encounter from an exponential distance
curve. It uses an abstract medium without tracking individual particles.

The suite repeats the established diagnosis and shortage cases and adds
otherwise matched bodies with every interbody link removed. Isolated controls
have the channel disabled, carry a message alone, carry usable energy alone,
carry both, or refuse uptake. The isolated local-probe control can diagnose
using its own sensors without spending time on unreachable requests.

The medium is represented by a distance-dependent encounter and structured
uptake, with parameters chosen for the simulator. Colombo et al. (2025) found
that crowding and interception could constrain vesicle dispersal in their
systems. Hirosawa et al. (2025) distinguished binding from internalization,
and Liu et al. (2025) reported selective uptake in their tested cell cultures.
Ripoll et al. (2026) review recipient interactions and cargo fate. The
resource balance is a simulator abstraction for usable cargo.
[Dispersal](https://doi.org/10.1002/jev2.70169) ·
[Internalization](https://doi.org/10.1038/s41467-025-57617-9) ·
[Selective uptake](https://doi.org/10.1002/jex2.70088) ·
[2026 review](https://doi.org/10.1038/s41580-025-00922-4)

#### Local production and supply-aware uptake

```bash
python -m proto_consciousness.tissue_study --metabolism --seeds 20 --pairs 96 --epochs 8 --cue-cases 12 > ramstead-metabolism-results.json
```

Each cell can hold a separate fuel store and convert some of it into usable
reserve each tick. The default cell starts with 1.2 units of fuel, converts at
most 0.20 units per tick, and stores 80% of that input as usable energy. The
initial fuel is paid out of the existing environmental budget. Unconverted
fuel and conversion loss are included in the energy accounting. Production
slows when the reserve approaches its capacity and stops when fuel runs out.

The recipient projects its reserve from its present store, estimated net
inflow and upkeep, local conversion rate, and remaining fuel. For an energy
offer it compares that projection against a four-tick reserve target. A
warning announces a prospective load and its deadline. The recipient asks
whether it can absorb the load on its own and keep its reserve above the
alarm floor. It can refuse the entire parcel without paying the unpacking
cost. Ordinary diagnostic messages without cargo or a load notice can still
be opened if the recipient can pay for uptake.

The rerun keeps the same 32-node layouts, diagnostic incidents, warning/sham
pairs, distances, and lead times. It compares the previous uptake policy,
current-store-only refusal, and forecast-based refusal under matched local
production. Further arms remove the packet channel, remove production, or
change only the recipient's production rate while preserving its starting
stores and the sender's physiology. The output counts sufficient-supply
refusals separately from late arrivals and insufficient unpacking funds.

#### Four 512-node stress runs

```bash
python -m proto_consciousness.scale_study --size 512 --with-32-control --seeds 4 --epochs 6 --pairs 30 --cue-cases 8 --jobs 4 > proto-consciousness-512-results.json
python scripts/visualize_scale.py proto-consciousness-512-results.json proto-consciousness-512.html
```

The visualization requires Matplotlib. It includes an interactive warning
heatmap, one actual learned topology, and repair rates broken out by distance
and seed. The [full result data](docs/experiments/proto-consciousness-512-results.json.gz)
includes the four independently learned networks' summary statistics and a
matched 32-node test at the near distances.

Each 512-node run starts with two regions of 256 cells. Per-cell resources,
wire costs, packet speed and loss, the warning load, and the diagnostic deadline
stay fixed. The wider ring increases the physical separation in node units.
The experiment separately extends packet lifetime from 9 to 64 ticks and funds
a release site with 3.2 reserve units by redistributing energy within its own
region. Those controls leave packet speed and distance-dependent loss unchanged.

- At distance 8 with 12 ticks of lead, 13 of 24 true-warning packets reached
  their intended recipient. All 24 recipients could handle the load locally.
- At distance 32 with 48 ticks of lead, native packets reached 0 of 24
  recipients. Extending lifetime reached 3 of 24. At 64, funding let every
  sender launch, but there were zero encounters in that cell. At 128 there
  was one encounter out of 24 and zero protected recipients.
- In wide diagnosis trials, local metabolism restored motion in 65.8% of cases
  using local probes alone, compared with 45.8% using local probes without
  production. Allowing packets matched the local-probe rate. Wide diagnostic
  trials delivered zero remote readings.

#### 1,024 nodes and a spreading shortage

```bash
python -m proto_consciousness.scale_study --size 1024 --seeds 4 --epochs 6 --pairs 30 --cue-cases 8 --jobs 4 > proto-consciousness-1024-scale.json
python -m proto_consciousness.front_study --size 1024 --with-512-control --seeds 4 --cases 4 --jobs 4 > proto-consciousness-1024-front.json
```

The first command repeats the 512-node ring test at 1,024 nodes, retaining
per-cell resources, physical node spacing, packet losses, and deadlines.
The second command uses adjacent 32-column sheets with face-to-face contacts
within each region and an unlinked interface. A shortage reaches one cell
first and spreads one grid step per tick. Each exposed cell experiences
seven ticks of extra work and receives 15% of its usual ambient intake.
The preparation action and its uptake obey that same local inlet constraint.
Cells share energy over their local contacts. The warning is addressed to
one cell, which can accept or refuse it based on its expected reserve.
The 512 and 1,024 runs match front radii, lead times, distances, and sham cues.

Wide ring repair with local production stayed at 65.8% at both sizes, with
zero remote diagnostic readings. In the broadest sheet case the front could
expose 117 cells at 1,024 nodes, compared with 108 at 512. At 1,024, the
forecast warning arm reduced the share of exposed cells crossing their
reserve floor from 96.6% to 91.3% in the broadest front. Work completion
and reserve-floor violations are scored separately.

The figure renderer takes a collected JSON with the 512 and 1,024 scale
studies under `ring`, keyed by size, and the complete spreading-shortage
result under `sheet`.

#### Traveling, synchronous, and shuffled preparation

```bash
python -m proto_consciousness.wave_study --size 1024 --seeds 4 --cases 4 --jobs 4 > proto-consciousness-wave-results.json
python -m proto_consciousness.wave_study --size 1024 --seeds 4 --cases 4 --jobs 4 --preparation-cap 30 > proto-consciousness-wave-capped.json
```

A parcel crosses the isolated interface to one receiver. Its warning becomes
available to surrounding cells after one tick per local contact hop, up to
nine hops. All arms use the same notice route and local reflex when work
actually arrives. A cell can use a phase gate to check its reserve and start
or cancel preparation. The existing tissue rules then govern conservation,
intake, and energy sharing.

The experiment prescribes the initial phases, aligning the receiver's open
phase to the tick before the announced onset. The traveling condition passes
phase along nearest-neighbor contacts with a one-tick delay. A reverse wave
travels inward. The synchronous condition gives every cell the receiver's
phase. The shuffled condition permutes the traveling offsets while retaining
their distribution and the receiver's phase. Each cell gets one gate opening
per four-tick cycle. The sensing and relay budgets are prepaid and identical
across arms, including a silent reference. Changes in preparation and resource
transfers can still change the energy spent on responding.

Each true load is tested at the predicted front speed and at twice that speed
with the same warning. Sham trials send a warning followed by ordinary intake
and work. Metrics separate reserve-floor violations, work left unserved, and
alert-driven preparation. False-warning recovery measures the time until all
alert-driven preparation clears and the largest decrease in mean reserve
relative to the matched silent trial. The report includes all trials and
separate paired analyses of the trials where the parcel was opened.

The capped sensitivity run imposes an experimental allowance of 30 paid
warning preparations per trial. A matched shuffled ranking resolves requests
that occur on the same tick. Its full-cap subset contains the opened cases
where all four rhythms used the entire allowance. The allowance equalizes
preparation payments in that subset. How long cells stay ready and how much
energy they subsequently receive can still vary.

In 116 opened true-warning cases, the aligned traveling schedule reduced
reserve-floor crossings to 14.3% at the predicted front speed, compared
with 40.7% under synchrony. At twice the speed the same schedules gave
57.8% and 54.2%. In the 95 matched-speed cases where all four rhythms paid
for 30 preparations, the traveling and synchronous rates were 52.2% and
53.5%. For the opened sham warnings in the uncapped run, alert-driven
preparation cleared 11.9 ticks after expected onset under the traveling
schedule and 8.6 ticks under synchrony. All scheduled work was served.

#### Conditioning with fixed tissue rules

```bash
python -m proto_consciousness.conditioning_study --size 512 1024 --seeds 16 --blocks 4 --jobs 7 > conditioning-results.json
```

Two copies of the two-sheet tissue stay alive through sixteen training windows.
Each sees the same eight spreading shortages and eight neutral packet attempts.
One receives a cue attempt eight ticks before every shortage. The control gets
the same cue and shortage counts in every four-window block. Half of its cues
precede a shortage and half precede an ordinary window. Packet costs and losses
use the existing channel, with matched packet draws in order of sending. The
payload carries a symbol and gives the recipient no information about a load,
its timing, or its location. Tissue rules and wiring are fixed throughout.

After 12 or 48 quiet ticks, the experiment forks each snapshot into matched
cue and silent trials. It checks for advance preparation, energy sharing,
reserve-floor crossings, and unserved work at the familiar shortage location
and at a location seven cells away. It uses a stronger test load so the
shortage can challenge tissue that has had time to replenish its reserves.
A second set of forks matches each cell's energy and fuel stores and the
shared ambient stock across training histories. The intervention leaves the
stored forecasts and in-flight local gifts alone. The experiment prepays a
larger ambient supply for the longer timeline and keeps the usual intake
rates. An explicit large-load notice exercises the existing preparation rule
as a positive control. The neutral cue and direct notice have the same packet
cost and encounter draw. This assay uses the sheet tissue's local response,
without a prescribed phase schedule.

Across 16 seeds per size, the neutral test cue reached the receiver in 14 of
16 paired histories at 512 nodes and 11 of 16 at 1,024. None of the opened
neutral cues elicited advance preparation. Every opened explicit warning did.
The same results held for the shuffled histories and at both quiet intervals.
Neutral packets caused no measured change in energy sharing before onset.

After 48 quiet ticks, 31 of the 32 history pairs still had different local
reserves. The cue changed how some unadjusted tissues fared under the familiar
shortage after it began, with effects in both directions across seeds. Once
stocks were matched, the paired and shuffled histories had identical
reserve-floor and unserved-work outcomes for every replay. The stronger
shifted shortage put all 21 exposed cells below the floor in every replay,
so that part of the assay had little room to distinguish histories. The
[full results](docs/experiments/proto-consciousness-conditioning-results.json.gz)
include the per-seed training counts, before-probe stock differences, and
matched outcomes.

#### Cell clocks, shared stress, and a local scratchpad

```bash
python -m proto_consciousness.cell_history_study --size 512 1024 --seeds 8 --blocks 4 --reversal-blocks 2 --jobs 7 > cell-history-results.json
```

Each cell has a clock with its own rate. A locally sensed dawn resets its
phase. The clock continues to run in darkness. The experiment sends a neutral
vesicle from an unlinked sheet to one cell. A different cell four contact hops
away can see its own inlet and work demand. Its report describes either a
normal inlet or an observed drop with an estimate of the resulting load.
Reports cost energy at both endpoints of each hop and move at most one hop per
tick. A missing report leaves the forecast untrained for that observation.

An opened cue leaves a trace for 19 ticks. A report received within that time
and in the same clock phase updates the receiver's estimate for the cue. Other
reports update its estimate of background risk. Every cell can write to its
own 32-entry scratchpad. Entries expire after 12 cycles. A write costs 0.020
energy and a read costs 0.025. The cue receiver can read up to three confirmed
outcomes matching the current phase and reporting cell. Recent outcomes help
it decide whether to send a paid forecast. The recipient uses its own reserves
and production forecast to decide whether to prepare. The central experiment
supplies the cue and physical load. The receiver learns their association
through packets.

Training uses 16 light cycles with matched counts of shortages and cues in
each half-cycle. The cue reliably precedes a shortage in the first half of
each cycle and is uninformative in the second. In eight reversal cycles the
cue predicts a normal inlet in the first half and a shortage in the second.
Held-out replays make no further association updates and begin after two
cycles of darkness. Each replay compares cue plus shortage, cue alone, and
shortage alone. Controls pool both clock contexts, disable the cue trace,
omit report contents while preserving the paid route, disable the scratchpad,
or shuffle the training contingency. Additional replays change just the
receiver's phase or erase just its notes after training. The test holds the
reporting site and the four-hop route fixed as the lattice grows.

In the eight-seed runs at each size, five held-out cues reached the receiver
in each phase. Initially the full model prepared on all ten delivered cues
in the predictive phase across both sizes and on three in the other phase.
Shifting just the receiver clock by half a cycle reduced preparation from ten
to three on the same predictive-phase trials. The phase-blind controller
prepared eight times in each phase. Removing the short cue trace or removing
the content of stress reports eliminated advance preparation.

After reversal, the full model prepared on all ten delivered cues in the new
predictive phase and on zero in the old phase. Erasing just the receiver's
scratchpad changed those counts to eight and one. The slow predictor and
clock were preserved in this control. Disabling the scratchpad throughout
training produced the same preparation counts as the erasure control.

In the new predictive phase, the full system raised the reporting cell's
minimum reserve by 0.43 and 0.52 energy units at 512 and 1,024 cells,
respectively, averaging over all seeds and comparing with a silent shortage
replay. The average number of exposed cells crossing the alarm floor fell by
0.625 at both sizes. Unserved work rose by 0.20 and 0.34 energy units,
respectively. The learned response improved reserve protection in these
conditions and incurred a work-service tradeoff. The
[full results](docs/experiments/proto-consciousness-cell-history-results.json.gz)
contain physical outcomes, message and memory costs, the final receiver log,
and all ablations.

#### Fixed-weight cellular memory, phase gating, and the workspace

```bash
python -m proto_consciousness.light_cone --size 512 --seeds 4 > unified-mechanisms-controlled.json
python -m proto_consciousness.organism --size 512 --seeds 4 > organism-independent-controls.json
```

- The gene regulatory network (GRN) assay matches eight cue times, eight
  shortages, elapsed training time, and washout between paired and unpaired
  histories. The unpaired shortages occur in a separate block before or after
  the cues. Three schedules vary the intervals between training windows. The
  report records the retained GRN latch, preparation at natural reserves,
  and preparation after a standardized reserve draw. A control replaces
  the receiver's latch and effector with their unpaired values while
  preserving the physical state.
- The combined organism starts each arm from the same conditioned snapshot.
  The slow planar drive changes the oscillator update. Measured local phase
  governs transport and workspace entry. Independent interventions block
  workspace entry or switch off extinction updating. Every recall arm settles
  for 12 ticks. The extinction arms get equal unreinforced exposures and one
  common recovery interval before recall. These are model interventions.
- In the distance and horizon sweep, every arm uses the same priced vesicle
  channel across the boundary. The receiver must open the warning before it
  can trigger either the workspace or direct wave dissemination. The reports
  include per-seed arrival, energy, distress, and unserved work. The wave and
  workspace comparison uses the same contact rule and counts each recipient
  once per burst. Relay activation uses the existing paid wake operation on
  sleeping shortcuts.

In the four matched 512-cell runs, consecutive pairings retained the GRN
latch in all four seeds. Inserting even one idle window between pairings
eliminated retention. The stored state drove preparation in four of four
consecutive-pairing probes after the reserve draw. At natural reserves,
no probes triggered preparation.

The slow drive by itself preserved recall and allowed extinction. During
the combined organism's recall test, distress fell from 49% to 0% with the
slow drive. During the separate distance sweep, the slow-drive configuration
passed zero of nine viability bins. With ordinary oscillator dynamics,
direct wave dissemination and the workspace both passed four of nine.
These are results for the reported layouts, timing, and four seeds.
[Mechanism results](docs/experiments/unified-mechanisms-controlled-512.json.gz) ·
[Organism results](docs/experiments/organism-independent-controls-512.json.gz)

#### Gift requests, directional hops, and spaced reinforcement

```bash
python -m proto_consciousness.mechanism_controls_study --size 512 --seeds 4 > mechanism-controls.json
```

Diffused urgency can still raise a cell's gift target. A donor with nearly
the same reserve as the recipient now sends only if the recipient has
prepared. Preparation still requires enough reserve to pay for it. Its
forecast subtracts an estimate of the additional load from the reserve at
the cell's planning horizon. The extra load is proportional to the part
of the urgency that came from neighbors, capped at the front's modeled
load. The comparison varies the transfer rule and preparation guard
independently and also tests unboosted gift targets.

The optional directional gate keeps the original crest check and also
requires a forward neighbor phase difference smaller than π/2. The study
compares the crest rule alone with two forward rules, one with a zero
minimum and one with a 0.10-radian minimum. All arms use paid warning
packets and the same phase and delivery seeds.

The optional fourth state in the fixed-weight GRN accumulates coincidence
between a cue and a shortage. It decays between exposures and increases
reinforcement on later pairings. The extinction rule still runs on an
unanswered cue. The comparison includes eight dense or spaced pairings,
one pairing, matched unpaired exposure, and probe and extinction controls.

Across four seeds and three distances, the gift guard and forecast kept
viability at 15.625% for six ticks, raised it from 34.375% to 43.75% for
ten ticks, and raised it from 56.25% to 87.5% for fourteen ticks. The gift
guard accounts for those gains. The forecast reduced fourteen-tick
preparations from 11 to 10 per run under that guard.

Across the same sweep, the 0.10-radian minimum cut ordinary-drive hops
from 48 to 14 and slow-drive hops from 24 to 2. The fourth GRN state
produced a preparation response in all four spaced-training seeds at both
gaps after the standardized reserve draw. The single-pair, unpaired, and
extinction probes produced no preparation. The
[full results](docs/experiments/mechanism-controls-512.json.gz) include the
controls and per-seed outcomes.

#### Long range and long lead times at 2,056 cells

```bash
python -m proto_consciousness.long_range_study --seeds 12 --jobs 8 > long-range-2056.json
python -m proto_consciousness.long_range_study --far --seeds 12 --jobs 3 > far-transport-2056.json
python -m proto_consciousness.long_range_study --far --start-seed 12 --seeds 24 --jobs 7 > far-transport-2056-holdout.json
```

The original sheet topology is split into two regions of 1,028 cells. A
sender crosses the boundary by vesicle from 4, 8, 16, or 28 cell spacings
away. The shortage begins 12, 24, 48, or 80 ticks after the first launch
opportunity and spreads across a fixed radius of four cells. Each exposed
cell experiences 16 ticks of low intake and extra work, and the trial runs
for 20 ticks after the last exposed cell finishes. This gives 52–120 ticks
per trial. The ambient energy stock is sized for that duration. Per-cell
intake and the costs of releases, uptake, gifts, and contact hops still apply.

The control has ordinary tissue physiology and receives no warning. We
count a distance–lead pair if the mean gain in the fraction of exposed
cells that always stayed above the alarm floor is at least 38 percentage
points over the control. Twelve seeds per pair establish the mean. The
outputs also record unserved work, packet and preparation costs, warning
arrival, and results against a control that receives and discards retries.
The radius and exposed workload are held fixed while the source moves.

The first comparison varies the vesicle lifetime, launch count, and method
of local forwarding after receipt. Its timed arms hold an early warning
until eight ticks before predicted onset. A sham shortage measures the
cost of preparing for a false warning. The far comparison keeps the same
local response and varies the number of launch attempts and whether those
attempts draw from one sender or several equidistant senders. Those senders
receive the same warning from the experiment. Both tests charge each sender
from its own reserves and use the ordinary vesicle cooldown and loss rules.

The main sweep ran 192 shortage cases across eight arms and 48 sham cases
across four arms. Direct wave dissemination with crest gating and the
workspace arm each passed zero of 16 distance–lead pairs. Retrying delivery
and forwarding over the same paid contacts without the crest gate passed
10 of 16, or nine against the matched launch schedule that discarded the
message. Delaying the open relay and acting on arrival passed the same ten
pairs. Delaying cut the mean prepared cell-ticks in sham trials from about
1,838 to 690. Acting on arrival left less work unserved on average in the
shortage trials.

At 28 sites and an 80-tick lead, four sends from one cell delivered a
warning in five of 12 runs and gained 23.4 percentage points over the
body-only control. Sixteen sends delivered in 11 of 12 runs and gained
51.6 points, at a mean warning cost of 7.34 energy units versus 1.79.
Sixteen sends also cleared the threshold at 48 ticks. Eight launches
distributed among equidistant senders gained 51.6 points at both tested
leads in this sample. The per-packet encounter probability is the same
for the equidistant sources. Their realized delivery counts can differ
between seeds and sender IDs.

On 24 fresh seeds at 28 sites, eight launches delivered in 20 of 24 runs
with either sender arrangement and gained 46.875 percentage points at
both 48 and 80 ticks. Sixteen launches from one sender delivered in 24
of 24 runs at both leads. They gained 53.906 points at 48 ticks and 56.25
points at 80 ticks, with roughly double the warning energy of eight
launches. Four launches delivered in 15 or 16 of 24 runs and fell short
of the 38-point threshold for both sender arrangements.

[Full sweep](docs/experiments/long-range-2056.json.gz) ·
[28-site transport comparison](docs/experiments/far-transport-2056.json.gz) ·
[24-seed holdout](docs/experiments/far-transport-2056-holdout.json.gz)

#### Independent mechanism assays at 2,056 cells

Run these from a checkout containing `long_range_study.py` and
`experience_study.py`. The long-range warning benchmark is the shared body
fixture for the sensing and binding assays.

```bash
PYTHONPATH=src python -m proto_consciousness.experience_study repair --seeds 12 --jobs 4
PYTHONPATH=src python -m proto_consciousness.experience_study binding --seeds 24 --jobs 4
PYTHONPATH=src python -m proto_consciousness.experience_study epistemic \
  --seeds 12 --start-seed 160 --development-seeds 24 --jobs 8
```

- Repair uses conserved fuel in a 2,056-cell local arena. Leave local
  production, detour flow and paid gap scouting enabled, then remove one in
  each paired repeat. The two layouts move the demand and turn the lesion.
- Binding writes two cues and one distractor into assigned phase slots.
  Independent feature and location pools compete for the same three-hop
  payload. Compare correct bindings and true recombinations with an open relay,
  a content-blind gain and shuffled phase assignments at the same hop cost.
- Epistemic sensing changes actual inlet and work on the original body. Fit
  action-conditioned likelihoods on development seeds and compare waiting,
  pausing, paid remote queries and an information-gain policy on fresh seeds.
  The report includes incorrect commitments, abstentions and service after the
  controller acts. Follow-up observations rerank an incumbent and a challenger.

Each intact repair route recovered in 24 of 24 trials across the two
layouts. Removing its required mechanism reduced recovery to zero.
After 32 ticks, phase slots recovered the correct feature–location pair
in 44 of 48 trials. The shuffled-slot and open-relay controls recovered
19 and two, respectively, at the same three-hop cost. The active sensing
policy made five correct and 14 wrong diagnoses at four spacings and
received no remote readings at 28 spacings. Essential service stayed near
its ceiling under all sensing policies.

[Repair trials](docs/experiments/repair-2056.json.gz) ·
[Phase-binding trials](docs/experiments/phase-binding-2056.json.gz) ·
[Epistemic sensing trials](docs/experiments/epistemic-sensing-2056.json.gz) ·
[Split-evidence pilot](docs/experiments/split-evidence-2056-pilot.json.gz) ·
[Split-evidence replication](docs/experiments/split-evidence-2056-replication.json.gz)

These are separate assays. The integrated cognitive light-cone experiment
still requires a moving disturbance, learned slot assignment and cross-task
interventions on the same body. The split-evidence fixture likewise uses
`long_range_study.py`. It reports the number of independent seeds and
bootstraps entire counterbalanced seed groups for paired Brier comparisons.

#### Repair after a second lesion

Run `python -m proto_consciousness.second_lesion_study` to follow one fuel
network through two lesions. Both a detour and a paid bridge can restore
sustained service after the second lesion. Only the longer detour misses
the deadline. The [protocol and held-out results](docs/experiments/second-lesion.md)
compare learned switching, calibrated fixed and reactive controls, and a
paid inspection of a surviving contact.

The [80- and 160-tick follow-up](docs/experiments/second-lesion-endurance.md)
keeps the original fuel and endpoint reserves and tracks service after a
bridge retires. A controller that starts with the same bridge and falls back
to a detour uses the fuel left in the depot.

The [five-lesion follow-up](docs/experiments/repeated-lesion.md) keeps one
body and a finite fuel budget through repeated damage. It compares paid
inspection with and without a belief carried from the previous lesion.

The [12-condition diagnostic study](docs/experiments/organism-diagnostics.md)
tests a bounded repair record under low fuel, injury, satiation, channel
faults and simulated action suppression. It scores recovery deadlines and
net service before promoting a change in repair policy.

The [reserve-goal study](docs/experiments/reserve-goals.md) tests whether
experienced fuel interruptions change the reserve a tissue actively
defends. It swaps, erases, and disrupts the energy-funded state that
stores the learned target.

The [changing-risk follow-up](docs/experiments/reserve-risk.md) keeps one
body through steady supply, repeated interruptions, and recovery. It measures
whether the regulator both builds a buffer and releases it when the inlet
becomes reliable again.

The [shared-depot study](docs/experiments/shared-goals.md) tests how a
learned reserve goal competes with bridge upkeep. The
[carrier-rule selection study](docs/experiments/evolved-goals.md) evolves
the rules that write and renew the reserve memory, then retests the
selected controllers with state swaps and erasure.

#### Matched-world tests of the internal model

Run `python -m proto_consciousness.internal_model_study` to replay waiting,
pausing work, and probing from the same simulated state. The study compares
ordinary transport with a control that removes random encounter loss, and
tests whether a cause-informed policy can improve net service under the
same action budget. The [protocol and trial records](docs/experiments/internal-model-validation.md)
cover the 128-cell pilot and the 2,056-cell runs.

#### Moving-front transfer and belief swap

Run `python -m proto_consciousness.front_transfer_study` to compare a
fixed-lag warning model with a spatial arrival-time model in the 2,056-cell
sheet. The [transfer and swap report](docs/experiments/front-transfer-and-belief-swap.md)
contains the frozen holdout protocol, results, and trial records.

#### Deadline-aware action with physiological observations

Run `python -m proto_consciousness.anticipatory_planner_study` to compare
reserve-only control, a local physiological ledger, and paid spatial
reporting. The [experiment report](docs/experiments/anticipatory-planner.md)
includes costs, held-out outcomes, and individual trial records.

#### Mitochondrial bioenergetics

`bioenergetics.py` models each cell's mitochondria in real units: membrane
potential (mV), oxygen use (nmol O₂/min/mg), NADH redox, mutant mtDNA load,
chain damage, matrix Ca²⁺, and the permeability transition. Pools share one
cytosolic ATP/ADP potential, so weak fragments sit lower and broken ones run
ATP synthase in reverse. Fission, polarization-gated fusion, Parkin mitophagy
and PGC-1α biogenesis run over hours. Parameters are fitted to published
neuron and brain-mitochondria values by `scripts/calibrate_bioenergetics.py`.

```bash
python -m proto_consciousness.mitochondrial_validation_battery
python -m proto_consciousness.mitochondrial_brownout_study --seeds 16
python -m proto_consciousness.mitochondrial_dynamics_study --seeds 16
```

The battery runs 13 checks against published behaviour, with knockout and
drug controls (Mfn, Drp1, Parkin, IF1, CypD; oligomycin, FCCP, rotenone).
The [model and battery report](docs/experiments/mitochondrial-bioenergetics.md)
lists the calibration targets and says which checks informed the tuning. The
[brownout study](docs/experiments/mitochondrial-brownout-study.md) and the
[dynamics study](docs/experiments/mitochondrial-dynamics-study.md) now run on
this physiology; `--physiology linear` restores the original dynamics model.

#### Bioelectric pattern memory

`bioelectric.py` adds ion-channel signalling in the spirit of Levin's
bioelectric work, without simulating ion concentrations. Each cell carries a
membrane voltage (an inward rectifier, a K leak, a mixed leak, an
ATP-powered pump and voltage-gated gap junctions), a slow channel-expression
level that locks a voltage state in over days, and a polarity signal that
moves only through open junctions and records where the head is. The pump
draws its power from the bioenergetic model each tick, so a fuel shortage
depolarizes tissue.

```bash
python -m proto_consciousness.bioelectric_study --seeds 12
python -m proto_consciousness.bioelectric_study --sensitivity --organism organism48
```

The study runs on the 48-cell organism and a 512-cell sheet: octanol-style
junction block giving permanent two-headed regenerates, regeneration from
different cut positions, cancer as disconnection, brownouts against pattern
memory, and how far one cell's voltage reaches. The
[report](docs/experiments/bioelectric-pattern-memory.md) gives the results,
what was tuned, and a cross-check against BETSE (`scripts/betse/`).

#### Paired-world repair on a continuous body

Run `python -m proto_consciousness.paired_repair_study` to test whether a
paid inlet reading changes the economically better repair. The
[paired-repair report](docs/experiments/paired-repair.md) describes the two
actuator timings, repeated lesions, masked and stale evidence controls,
and the archived results. This assay uses 12 to 14 simulated units.

#### Retaining a completed repair

Run `python -m proto_consciousness.repair_retention_study` to test when an
installed bridge is worth keeping after the primary conduit is restored.
The [retention report](docs/experiments/repair-retention.md) compares
immediate retirement, a grace period, and retention under later returning
and displaced lesions. It includes a control that retains the physical
bridge while the planner evaluates its choices using cold-repair costs.

## Layout

| Module | Role |
| --- | --- |
| `contract.py` | Bounds, costs, gates, and the reference choices below |
| `physics.py` | Energy ledger, antisymmetric transfers, heat |
| `modulation.py` | Leaky bounded update of `g`, with the two uncertainties kept separate |
| `bayes.py` | Likelihood table, posterior, residual monitor |
| `policy.py` | Hand-written score: viability, value of information, cost |
| `messages.py`, `routing.py` | Delayed messages, 2×4 lattice, column cut |
| `simulator.py` | Synchronous reference tick, plus a seeded async schedule |
| `checks.py` | The stage A and B episodes |
| `stage_c.py` | Delayed shortages, both couplings, mutable links, the combined constraint |
| `stage_d.py` | Fault filter, diagnostic probes, brownout versus world change |
| `future.py` | Stage list, untrained learning track, empty workspace, light-cone and access stubs |

One synchronous tick:

1. Settle transfers that have arrived, and deliver messages whose delivery tick has come. Fold that evidence into the posterior.
2. Read a noisy local packet (energy, heat, contact). The hidden cause is not in the packet.
3. Update the urgency signal `D` and, unless `g` is clamped, the modulatory state.
4. Choose actions from that snapshot.
5. Resolve transfer requests together, scaling each unit's outflows to the stock not already committed to basal cost and the action.
6. Apply costs, motion, heat, and uptake.
7. Fold the acting unit's own new observation and queue anything a neighbor must carry.
8. Record the ledger, provenance, and distress-time.

An async schedule applies each unit's transfers immediately in a seeded order.
A gift can be spent onward in the same tick. The synchronous schedule cannot.

## Stage status

| Stage | Status |
| --- | --- |
| A. One loop | Implemented. One unit, two-cause arena, energy and heat ledger, bounded `g`, Bayesian table, hand-written policy. |
| B. Collective inference | Implemented. Complementary weak probes, precise remote probe, 8-unit lattice, hop cost, residual monitor. |
| C. Anticipation, body, and repair | Implemented. Delayed shortages, both couplings at equal bytes, mutable links with strain readouts, opacity ablation, combined cooling-plus-bottleneck. |
| D. Organism as a target of inference | Implemented. Learned diagnostic probes, matched initial errors, correlated brownout with abstention. |
| E. Collective attention | Deferred. The tick already calls an empty one-slot workspace. |
| F. Flexible access | Deferred. Binding, rehearsal, report, attention model. |
| G. Growth | Deferred. Same rules at 8, 32, and 128. Do not scale past 32 without the welfare review below. |
| H. Substrate experiments | Documentation only. No hardware port. No result at this stage is a claim of experience. |

The matched learning track (`future.LearningTrack`) stays unready. The
simulator will not take actions from it until a predictor has been checked
against this simulator, which is the order the design asks for.

## Welfare gate

Distress-time is logged from stage A: ticks on which urgency `D` is at or
above 0.55, and ticks on which that happens with no reserve left to act.
The heat episodes that drive `D` are capped (default 12 high-urgency ticks,
shorter in the logging check) by removing the heat leak. Tasks used here have
a rest or a probe that can bring urgency back down.

Before scaling past 32 units in stage G, and before any stage H experiment
with physical stakes, rescore the design's indicator table and have it
reviewed by someone outside the build. Proceed, modify, or stop on that
review. This repository does not perform that review.

## Choices where the design left the rule open

These are reference choices for this pass, not claims about consciousness.

- **Two horizons.** `D` is the logistic urgency of the worst viability margin over a fixed monitor of 4 steps under the default rest policy. Planning depth is a separate component of `g` and sets how far a candidate move is rolled out. A fixed monitor lets a slow bodily trend raise `D` before depth has lengthened.
- **Direction of `g`.** Sustained positive revisions in `D` raise plasticity and planning depth. Unexpected uncertainty (an error larger than the noise the unit already models) lowers that channel's weight and raises policy temperature. Expected uncertainty does not. Low reliability lowers the weight. Corroboration blunts the weight drop. The trace holds while the forecast is still worsening and decays when the revision is negative, so `g` leaks back instead of latching.
- **Memory.** The posterior is a full Bayesian update, so the table stays auditable. Plasticity `η` blends a separate trace toward that posterior and updates reliability. Channel weights exponentiate the likelihood.
- **Resolved and residual.** A known cause is resolved at posterior 0.75. An observation is flagged when its marginal likelihood under the known causes is below 0.05. The posterior is then left unchanged. The ungated table, on the anomalous move used here, would have committed to obstruction and chosen a detour.
- **Two different probes.** The ambiguity result uses a weak internal view and a weak external view (likelihood 0.72 against 0.28). Neither symbol reaches 0.75; the modal pair reaches about 0.82. Noisy trials are less tidy: the exact rate at which both views correctly resolve an obstruction is about 0.52, because conflicting draws stay unresolved and a minority resolve the wrong way. The message-cut comparison uses the modal draws, which are unambiguous about the mechanism. The reserve result uses a precise remote look (0.90 against 0.10) against the cheap weak internal probe. Two equally informative probes would not change order with reserve, because the cheaper one has the higher net score whenever both are affordable.
- **Cost.** A spend that would leave `E` below 8 is infeasible. A spend that stays viable still costs more as the cushion above that floor shrinks. Stage A's "whether to probe" comparison uses task reward 0.8. Stage B's "which information" comparison uses task reward 2.0. The same prior is used in both, so the uncertainty matches. The remote cost is 3 hops × 1.6.
- **Message cut.** The cut is every edge between column 1 and column 2 of the 2×4 lattice. That disconnects the actor (cell 0) from the window (cell 3). Forwarding does not search for a way around.
- **Risk-cost control.** The utility already includes breach. The extra control adds a penalty on the immediate energy margin and holds `g` at its resting value. It does not lengthen the rollout. A separate trial sets only planning depth to 3, with every other component at rest, so the motor switch can be attributed to depth.
- **Body held fixed for the motor comparison.** The heat exposure runs free, clamped, and risk-cost units on the same rest policy, so `E` and `T` match while `g` diverges. The later move-versus-rest choice uses those `g` vectors on one shared body (`E=30`, `T=40`) and one shared trap cue three steps out.
- **Stage C alarms.** A reserve is in local distress below 14. Heat is in local distress at 55 or above, and comfortable at 50 or below. A delayed shortage starts at energy 26, drains 18, and is met by a gift of 12. The gift and the cue each move one hop per tick. A shipment dispatched on the cue tick is on site at the start of tick `hops`, before a shortage scheduled for that same tick. Horizons shorter than `hops` fail. That is the reported failure boundary.
- **Stage C couplings.** Both modes send one quantized word up and one down per slow step, at the same bit width (4 bits in the calibration, 2 bits for the combined command). Two-way quantizes the residual over [-8, 8] and adds it to the prediction. Feedforward replaces the prediction with the raw value quantized over [0, 80]. The forecast is stored on the organ; replacing a cell clears only that cell's copy.
- **Stage C body.** Four training loads raise the gap edge from conductance 0.2 to 1.0. The route is open when conductance is at least 0.8 and latency is 1 hop. A memory reset clears the controller label and leaves the edge. A structure reset restores the baseline edge and leaves the label. Strain at or above 0.8 selects a repair. The opacity ablation zeros the strain channel. Delivery reads conductance, so it still runs. The test-time task is which of three conducting edges is fatigued, and that has no other cue.
- **Stage C combined constraint.** Base heat 40, spike +30, each coolant unit cancels 8, and comfort needs 4 units on site before tick 6. The main link carries 1 unit at a time and takes 2 ticks, so it lands 2 units before the spike. The shunt carries a single packet of up to 6 and also takes 2 ticks, but it starts closed. Solo cooler and solo hauler never open it. A static body cannot. With no alternate edge, neither coupling can clear the spike. The feedforward command quantizes the need of 4 onto [0, 15] at 2 bits and sends 5. Two-way sends 4. Feedback-after-failure wastes the failed 1-unit haul, then opens the shunt.
- **Stage D faults.** Four causes share one initial shortfall, likelihood 0.90 and error 1.0, so the posterior stays uniform. A reference probe, an external probe, and an actuator probe identify sensor bias, a world change, and a weak actuator. A link fault stays at one half on those probes and is identified by a round-trip ping. Scripted trials show the characteristic outcome four times when a probe's true rate is at least 0.70 or at most 0.30, and both outcomes equally otherwise. Held-out trials use seed 1, sixteen per cause. The agent may run at most four probes and one repair. It commits only if the leader is at least 0.60 and ahead by at least 0.20. Otherwise it abstains.
- **Stage D baselines.** Passive always names the first tied cause. Fixed trust treats every shortfall as a world change. Reliability-only lowers sensor trust and, with no probe, always names the sensor. Fault detection reports an unnamed fault, which is never a cause. The multiclass Brier score uses the distribution the policy acted on. The binary Brier score is the squared error of the probability on the true cause.
- **Stage D brownout.** The local shortfall is likelihood 0.80 for both an internal brownout and a world change, so the agent abstains. A healthy neighbor is likelihood 0.90 under the brownout and 0.20 under a world change. The neighbor packet takes one hop when the relay is healthy and two hops when the brownout slows it. The internal label is allowed only after that packet arrives, and only at posterior 0.70 with a margin of 0.20. A recovery reading, likelihood 0.75 versus 0.10, is the other internal cue. The fixed-trust baseline still calls both the clear brownout and the ambiguous shortfall a world change.

## What the pass table is

The runner's rows are the stage A–D pass conditions from the design's
implementation table, plus the stage C coupling check that the two regional
rules are actually distinct. A row passes only when the measured numbers meet
the gates in `checks.py`, `stage_c.py`, and `stage_d.py`. The tests assert
those numbers directly. Distress-time is printed under the table and is not
one of those gates.

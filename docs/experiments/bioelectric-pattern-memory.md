# Bioelectric pattern memory

`src/proto_consciousness/bioelectric.py` and `bioelectric_study.py` add ion-channel
signalling to the model organism, in the spirit of Michael Levin's bioelectric work:
cells hold a membrane voltage, share it through gap junctions, and the tissue uses the
resulting pattern as a memory of its body plan. The aim was the behaviour, not a
full electrodiffusion simulation. BETSE, the Levin lab's simulator, was installed and
run here as a cross-check (section 6).

Results below are from `python -m proto_consciousness.bioelectric_study --seeds 12`
(raw output: `bioelectric-pattern-memory-results.json.gz`).

## 1. The idea in one paragraph

A cell's voltage can sit in one of two stable states, polarized (about −70 mV) or
depolarized (about −15 mV). A brief push flips it (short-term memory). If the cell
stays flipped for a day or two, its channel expression follows the voltage and locks
the state in (long-term memory). Heads are depolarized, trunk is polarized. A third
quantity, a polarity signal that moves only through open gap junctions, records where
the head is. After a cut, each fresh wound reads which way the signal runs across it
and becomes head or tail accordingly. Block the junctions while the wound decides and
it cannot read the signal, so both wounds become heads, and the two-headed plan is
then remembered through later cuts in plain water. That is Levin's octanol experiment.

## 2. The model

Three numbers per cell, three timescales.

**Voltage, seconds.** An equivalent circuit (mV/s):

```
dV/dt = − x (g_kir r(V) + g_kleak)(V − c E_K)     inward rectifier + K leak
        − g_leak (V − c E_leak)                      mixed Na/Cl leak
        − pump · a                                   electrogenic Na/K pump
        − g_gj Σ w_ij (V − V_j)                      gap junctions
        − I_signal + I_ext                           polarity drive, wounds/drugs
```

`r(V)` closes the inward rectifier as the cell depolarizes. That positive feedback is
what gives one cell two stable voltages (the mechanism in Cervera et al. 2014 and
Law & Levin 2015). Junction openness `w_ij` falls when neighbours' voltages differ
(voltage-gated connexins) and is zero when blocked. `a` is the pump's power, taken
each tick from the mitochondrial model (`bioenergetic_tissue.py`); `c`, the ion
gradients, runs down toward `a` when the pump fails. The pump is served first within
the cell's essential ATP budget, so it keeps full power until delivery falls below
60% of essential demand.

**Expression, days.** `x` (K-channel expression, 0–1) drifts toward 0.80 in
polarized cells and 0.25 in depolarized ones (36 h time constant), plus a small
genomic gradient (±0.06, anterior lower). An isolated cell is depolarized-only below
x ≈ 0.35, bistable between 0.35 and 0.65, polarized-only above.

**Polarity signal, hours.** Every cell except a consolidated head (x < 0.33) makes
`s`; heads destroy it; it spreads only through open junctions, with a range of a
quarter of the body. So `s` is low at the head and rises toward the tail. Each cell
compares its own `s` with `r`, the junctional average of `s` around it (range half
the body). A cell clearly above that average (ratio over 1.06) gets a hyperpolarizing
current of up to 10 mV/s. That tips a fresh, still-bistable wound toward trunk. It
cannot flip a committed head: cells below x = 0.40 have lost competence and ignore
the signal.

Cost: about 10 ms per simulated hour for 512 cells, bioenergetics included.

### Body plans

| Organism | Grid | Head | Standard cut | Signal range | Average range |
| --- | --- | --- | --- | --- | --- |
| `organism48` | 12 × 4 (the mitochondrial dynamics geometry) | 2 columns | columns 3–8 | 3 cells | 6 cells |
| `sheet512` | 32 × 16 | 4 columns | columns 8–23 | 8 cells | 16 cells |

A developed body starts with a depolarized head cap and matures for 10 days. A cut
removes columns. Each real cut face gets a blastema (head-width deep): those cells
lose 0.30 of their expression (±10% per cell) and carry a 40 mV/s wound current for
6 hours. "Regrowth" restores full length: the fragment's ends keep their width and its
middle stretches. Morphology is read from voltage: an end is a head when at least half
its cells are depolarized.

## 3. How a wound decides

In a coupled fragment cut from a normal animal, the front wound sits below the local
average of the signal and the back wound sits above it. The back wound gets the
hyperpolarizing drive while it is still bistable and becomes trunk; the front wound
consolidates as head. Because the cue is direction, not level, a fragment from far down
the tail (signal high everywhere) still finds its front.

With junctions blocked, each wound sees only itself: ratio 1, no drive, so both
consolidate as heads. Once consolidated, each head destroys the signal around it, and
after the block lifts the signal is low at both ends and high in the middle. That
pattern is self-sustaining, and it is what a later cut reads.

Inside a coupled fragment, the first wound to consolidate becomes a sink and pushes
the other end above the average. That is lateral inhibition: one head wins. The
competence cut-off is what lets a remembered two-headed plan survive it. Both ends of
a two-headed fragment read "head" and commit before either can inhibit the other.

## 4. Results

### 4.1 Two heads and memory (Levin's octanol experiment)

Standard trunk cut. Water, or junctions fully blocked for 72 h ("octanol"). Then the
animal is regrown and cut twice more in plain water.

| | organism48 (12 animals) | sheet512 (12 animals) |
| --- | --- | --- |
| Intact animals one-headed | 12/12 | 12/12 |
| Water, first cut | 12 one-headed | 12 one-headed |
| Water, later cuts | 24/24 one-headed | 24/24 one-headed |
| Octanol, first cut | 12 two-headed | 12 two-headed |
| Octanol, later water cuts | 20/24 two-headed | 12/24 two-headed |
| Two-headed through all three cuts | 9/12 | 4/12 |

Dose (8 animals per row; "recut" is one later cut in water):

| Block | organism48 first | organism48 recut | sheet512 first | sheet512 recut |
| --- | --- | --- | --- | --- |
| none | 8 one-head | 8 one-head | 8 one-head | 8 one-head |
| 6 h | 8 one-head | 8 one-head | 8 one-head | 8 one-head |
| 9 h | 8 one-head | 8 one-head | 8 one-head | 8 one-head |
| 12 h | 8 one-head | 8 one-head | 7 one-head, 1 two-heads | 7 one-head, 1 two-heads |
| 24 h | 8 two-heads | 8 two-heads | 8 two-heads | 5 two-heads, 3 one-head |
| 72 h | 8 two-heads | 7 two-heads, 1 one-head | 8 two-heads | 6 two-heads, 2 one-head |
| 72 h at 25% | 8 one-head | 8 one-head | 8 one-head | 8 one-head |
| 72 h at 50% | 8 one-head | 8 one-head | 8 one-head | 8 one-head |
| 72 h at 75% | 8 one-head | 8 one-head | 6 two-heads, 2 one-head | 4 one-head, 4 two-heads |

A full block has to outlast commitment (about a day) to work. Shorter blocks lift
while the back wound is still competent, and it reads the signal and becomes tail.
Partial block mostly fails: at 25–50% the signal still gets through. At 75%, it works on the sheet (6 of 8) but not on the small organism. Levin's worms give partial
penetrance after a few days of octanol; ours is all-or-none by duration, because every
animal's wounds commit at about the same time. Persistence is where the variation
shows up: on the sheet, half of the later cuts went back to one head.

No cryptic phenotype appeared: no octanol animal looked one-headed and then made two
heads after a later cut. In this model a fragment that leaves the block one-headed has
already rebuilt a normal gradient.

### 4.2 Regeneration to the same target

Four cut positions per organism, 8 animals each. "No polarity signal" sets the drive
to zero; "no consolidation" freezes expression.

| Variant | Organism | Cut (columns kept) | Outcomes |
| --- | --- | --- | --- |
| full | organism48 | 2–7 | 8 one-head |
| full | organism48 | 3–8 | 8 one-head |
| full | organism48 | 3–11 | 8 one-head |
| full | organism48 | 5–10 | 8 one-head |
| full | organism48 | **one-head rate** | **1.00** |
| full | sheet512 | 4–19 | 8 one-head |
| full | sheet512 | 5–31 | 8 one-head |
| full | sheet512 | 8–23 | 8 one-head |
| full | sheet512 | 15–30 | 8 one-head |
| full | sheet512 | **one-head rate** | **1.00** |
| no polarity signal | organism48 | 2–7 | 8 two-heads |
| no polarity signal | organism48 | 3–8 | 8 two-heads |
| no polarity signal | organism48 | 3–11 | 8 one-head |
| no polarity signal | organism48 | 5–10 | 6 two-heads, 2 one-head |
| no polarity signal | organism48 | **one-head rate** | **0.31** |
| no polarity signal | sheet512 | 4–19 | 8 two-heads |
| no polarity signal | sheet512 | 5–31 | 8 one-head |
| no polarity signal | sheet512 | 8–23 | 8 two-heads |
| no polarity signal | sheet512 | 15–30 | 8 two-heads |
| no polarity signal | sheet512 | **one-head rate** | **0.25** |
| no consolidation | organism48 | 2–7 | 6 headless, 2 one-head |
| no consolidation | organism48 | 3–8 | 8 headless |
| no consolidation | organism48 | 3–11 | 5 headless, 3 one-head |
| no consolidation | organism48 | 5–10 | 4 headless, 4 one-head |
| no consolidation | organism48 | **one-head rate** | **0.28** |
| no consolidation | sheet512 | 4–19 | 8 one-head |
| no consolidation | sheet512 | 5–31 | 8 one-head |
| no consolidation | sheet512 | 8–23 | 8 one-head |
| no consolidation | sheet512 | 15–30 | 5 two-heads, 2 reversed, 1 one-head |
| no consolidation | sheet512 | **one-head rate** | **0.78** |

The full model restores one head from front, middle, back and tail-end fragments.
Without the signal, wounds have no polarity cue and mostly both become heads (only a
fragment with one cut face is reliably one-headed). Without consolidation, the small
organism usually loses the new head (wounds never commit), so there the slow expression
layer is what turns a voltage state into a body part. On the larger sheet, wider
blastemas hold their voltage state well enough on their own for most cuts. The
exception is the back fragment, where polarity breaks down: two heads or a reversed
animal.

### 4.3 Cancer as disconnection

A trunk patch gets a depolarizing leak (×4), then 7 days. Patch sizes: organism48 1
cell (large arm 3 × 3 = 9); sheet512 5 × 5 = 25 cells (large arm 9 × 9 = 81).

| Arm | organism48 patch depolarized | mean mV | sheet512 patch depolarized | mean mV |
| --- | --- | --- | --- | --- |
| control | 0% | -74 | 0% | -74 |
| oncogene coupled | 0% | -60 | 100% | -7 |
| oncogene uncoupled | 100% | -7 | 100% | -7 |
| uncoupled hyperpolarized | 0% | -66 | 0% | -66 |
| oncogene coupled large | 100% | -7 | 100% | -7 |

On the small organism, coupled neighbours hold a one-cell oncogenic patch polarized.
Cut its junctions and the same patch escapes to about −7 mV. Forcing hyperpolarization
(Kir ×3) brings it back even while disconnected. A 3 × 3 patch overwhelms its
neighbours even when coupled, and so do both sheet patches (25 and 81 cells). So
normalization by the collective works only below a size between 1 and 9 cells.
Forced hyperpolarization rescues at every size. Nothing spilled into surrounding
tissue. The direction matches Levin's results (Chernet & Levin 2013). The size
threshold is this model's own result.

### 4.4 Energy versus memory

Fuel cut for a period, 5 days of recovery, then the standard cut. "Pump" is the lowest
mean pump power during the outage.

| Outage | Pump (48 / 512) | organism48 after recovery / after cut | sheet512 after recovery / after cut |
| --- | --- | --- | --- |
| none | 1.00 / 1.00 | 8 one-head / 8 one-head | 8 one-head / 8 one-head |
| deep 6h | 0.00 / 0.00 | 8 one-head / 8 one-head | 8 one-head / 8 one-head |
| deep 12h | 0.00 / 0.00 | 8 one-head / 8 one-head | 8 one-head / 8 one-head |
| deep 24h | 0.00 / 0.00 | 8 one-head / 8 one-head | 8 one-head / 8 one-head |
| deep 72h | 0.00 / 0.00 | 8 disordered / 8 disordered | 8 disordered / 8 disordered |
| mild 72h | 0.89 / 0.89 | 8 one-head / 8 one-head | 8 one-head / 8 one-head |
| half 72h | 0.49 / 0.49 | 8 disordered / 8 disordered | 8 disordered / 8 disordered |

A total pump failure wipes the voltage pattern within an hour, but expression holds the
plan: up to a day without pump power, the body comes back one-headed and regenerates
normally. Three days of total failure, or three days at half pump power, push
expression across the bistable window everywhere, and the tissue ends depolarized
throughout ("disordered"), with no head-trunk pattern to regenerate from. A real cell
would probably die before then. The point is the ordering: short-term memory
(voltage) is lost first, long-term memory (expression) about a day later.

### 4.5 How far one cell's voltage reaches

A 60 mV/s depolarizing current into one trunk cell, junction strength scaled.

| Coupling | organism48: centre shift, cells over 1 mV, reach at 10% | sheet512: centre shift, cells over 1 mV, reach at 10% |
| --- | --- | --- |
| ×0.0 | 16.1 mV, 1, 0 cells | 16.4 mV, 1, 0 cells |
| ×0.25 | 9.2 mV, 2, 1 cells | 9.2 mV, 1, 0 cells |
| ×1.0 | 4.6 mV, 5, 2 cells | 4.5 mV, 5, 1 cells |
| ×4.0 | 1.9 mV, 1, 4 cells | 1.7 mV, 1, 3 cells |

Voltage alone travels about one to two cells. Stronger coupling spreads the change
further but dilutes it. Long-range coordination in this model comes from the slow
polarity signal (range 3 or 8 cells, set as a fraction of body length), not from
voltage spread. BETSE agrees that voltage influence is local (section 6).

### 4.6 Parameter sensitivity

`--sensitivity` scans the drive strength and the ratio threshold on organism48 (4
animals) and checks four things: water gives one head, octanol gives two, and front
and back fragments each give one head.

| Drive (mV/s) \ ratio | 1.02 | 1.04 | 1.06 | 1.08 | 1.12 |
| --- | --- | --- | --- | --- | --- |
| 6 | pass | pass | pass | fails back | fails water, front, back |
| 8 | pass | pass | pass | fails back | fails back |
| 10 | pass | pass | pass | pass | fails back |
| 12 | fails back | pass | pass | pass | fails back |
| 14 | fails back | pass | pass | pass | fails back |
| 18 | fails octanol, back | fails back | pass | pass | pass |

## 5. What was tuned, and what failed on the way

Tuned to make the experiments work: drive strength (10 mV/s) and threshold (1.06), the
signal and average ranges (a quarter and a half of body length), signal turnover
(24 h), blastema depth and dedifferentiation (0.30), wound current (40 mV/s for 6 h),
the competence cut-off (0.40), the oncogenic leak (×4), and the pump's priority (60%
of essential supply). Rest levels, rectifier shape and junction gating were set once
from typical values and not fitted.

Designs that failed, in order:

1. **A head-promoting signal** that lowered trunk expression near heads. After the
   block lifted it flooded small fragments, and they converged to an intermediate state
   and lost their heads.
2. **Expression spreading between cells** as the memory. One-column heads were eroded.
3. **Reading the signal's level** (a steep threshold on `s`). It worked for middle
   fragments, but no single threshold suited both front fragments (low signal) and
   back fragments (high signal). Whichever end the threshold favoured, the other failed.
4. **Direction reading without a competence window.** Octanol gave two heads, but a
   later cut always reverted to one: whichever wound committed first became a sink and
   flipped the other. Adding competence fixed it. At a cut-off of 0.36, about a fifth
   of later cuts on organism48 stayed two-headed. At 0.40 (used), 20 of 24 did on
   organism48 and 12 of 24 on the sheet. In a quick test, cutting the genomic gradient
   from ±0.06 to ±0.02 also gave full persistence. The genome's head-to-tail bias is
   what tips a symmetric two-headed fragment back to one head.

Two bugs were found and fixed along the way. Regrowth did not copy the junctional
average, which briefly drove every cell at full strength. A light-cone run at 4×
coupling was numerically unstable until junction steps were substepped.

## 6. BETSE cross-check

BETSE 1.5.1 (the attached source) installs and runs here headless. Runs take about
1.5 minutes each for 64–228 cells. `scripts/betse/betse_driver.py` drives its Python
API; `scripts/betse/betse_crosscheck.py` reruns everything below. The summary is in
`bioelectric-betse-crosscheck.json`.

| Check | BETSE | Reduced model | Verdict |
| --- | --- | --- | --- |
| Rest with Kir2.1 | −46 to −76 mV as Kir rises at low Na; −3 to −28 mV at 3× Na | −71 mV trunk, −13 mV head | Same range |
| Bistability | None. Depolarizing pulses (6 settings) and hyperpolarizing pulses (2 settings) all return to the starting level | Built in (literature mechanism) | **Disagree** |
| Pump block | −66 → −33 mV within 5 s, then slow drift (−32.5 mV after 4 min); −73 mV after unblock | ~1 mV immediate; gradients run down over ~5 min to about −1 mV | **Disagree on the time course** |
| Depolarized patch, reach | +28 mV patch; neighbours −50 mV at 10–15 µm, −58 at 20–30 µm, −65 at 45+ µm | about 1–2 cells | Both local |
| Patch, junctions blocked | Identical to coupled | Coupling decides normalization | **Disagree on mechanism** |

What this means:

- **Bistability is not something BETSE's Kir2.1 tissue shows with these settings.**
  The reduced model's two voltage states rest on the published minimal models (Kir plus
  a depolarizing conductance; Cervera et al. 2014, 2016; Law & Levin 2015), not on this
  BETSE configuration. Other BETSE channel sets might show it; we did not search
  further.
- **The pump's electrogenic share is much larger in BETSE.** Our pump acts almost only
  as a gradient keeper. That matters for second-to-minute responses, which the hourly
  tissue tick does not resolve. It does not change the hour-scale results.
- **In BETSE the patch's influence moves through the extracellular space,** not the
  junctions: making the patch insular changed nothing. Our model has no extracellular
  space, so it routes all communication through junctions. Both agree that voltage
  influence is local, a few cells, which is why the long-range work is given to the
  slow signal.

## 7. Caveats

- This is a phenomenological model. "Head" means a depolarized end, not tissue that
  grows; regrowth is a stretch of the fragment's pattern.
- The two-head result needs the direction-reading rule and the competence window,
  and both are choices made to reproduce Levin's outcome. They are biologically
  plausible (cells reading junctional flux; competence windows in development) but not
  derived from data.
- Penetrance of the first two-headed regenerate is all-or-none by block duration,
  where real worms give partial penetrance. Persistence through later cuts is partial
  (organism48 83% of later cuts, sheet 50%). The cryptic phenotype did not emerge.
- Energy coupling is one way: voltage does not change ATP demand. A wound current, an
  oncogenic leak or a cell held depolarized costs no extra ATP.
- Junctions are gated differently for current and for the polarity signal. Current
  through a junction falls steeply when the two voltages differ (to under 1% across a
  head–trunk boundary). The signal and its average pass through any junction that is not
  blocked. The mechanism needs this: a head that sealed itself off from the signal could
  not act as its sink. Physically, it assumes the connexins pass the signal molecule
  even while voltage-gated shut to current.
- The sheet uses plain grid links, not the region-partitioned `sheet_links` of the
  valence-field studies. 512 cells, not 2,056, to keep the full study under an hour.

## References

- Levin M. (2014, 2021) reviews of bioelectric pattern memory and morphospace.
- Oviedo N.J. et al. (2010) Long-range neural and gap junction protein-mediated cues
  control polarity during planarian regeneration. *Dev Biol*.
- Durant F. et al. (2017) Long-term, stochastic editing of regenerative anatomy via
  targeting endogenous bioelectric gradients. *Biophys J*.
- Cervera J., Alcaraz A., Mafe S. (2014, 2016) bistability in multicellular
  bioelectric models. *Sci Rep*.
- Law R., Levin M. (2015) Bioelectric memory: modeling resting potential bistability
  in amphibian embryos and mammalian cells. *Theor Biol Med Model*.
- Chernet B., Levin M. (2013) Transmembrane voltage potential is an essential cellular
  parameter for the detection and control of tumor development. *Dis Model Mech*.
- Pietak A., Levin M. (2016) Exploring instructive physiological signaling with the
  bioelectric tissue simulation engine (BETSE). *Front Bioeng Biotechnol*.

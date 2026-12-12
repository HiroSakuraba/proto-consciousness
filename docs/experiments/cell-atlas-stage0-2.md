# Cell atlas matching: stages 0 and 2

This note covers the first two stages of the cell-atlas plan. It uses the single-compartment cells in `cell_model` (main at 67cafb7, after PR #37).

- **Stage 0** builds the reference: the atlas genes for every part of the model, and the electrophysiology targets for each type.
- **Stage 2** fits one cell per neuronal family to those targets, with the genes as a prior.

The code is in `src/proto_consciousness/cell_atlas.py`; `fit_families(..., processes=4)` reruns stage 2. The reference tables are in `docs/experiments/cell-atlas/`.

## Data

The data are not stored in the repo. The atlas plan gives the download links.

- **Scala et al. 2021, mouse MOp Patch-seq.** From the berenslab `mini-atlas` repository:
  - 1,329 cells, recorded at room temperature;
  - 185 cells recorded at physiological temperature;
  - exon counts and the authors' electrophysiology features for each cell.
- **Allen mouse cortex + hippocampus 10x.** The trimmed means per cluster:
  - 387 clusters in total;
  - hippocampal clusters are dropped;
  - the rest are grouped into cortical subclasses.

## Stage 0: reference tables

| File | What it holds |
|---|---|
| `patchseq_part_expression_cpm.csv` | Each part's summed gene CPM, as the median over cells of each Patch-seq family. |
| `allen_part_expression_cpm.csv` | The same parts from the Allen trimmed means, per subclass, non-neuronal types included. The trimmed means are log2(CPM+1), so they are converted back to CPM before a part's genes are summed. |
| `patchseq_ephys_targets.csv` | Median and quartiles of 11 Scala features, per family, at both temperatures. |
| `fit_targets_36C.csv` | The 36 °C targets used in the fit. |

Parts the model doesn't have yet are listed too, by the genes that mark them: T-type Ca, Kv4, NKCC1, KCC2, Aqp4, Glul, myelin, Cx47/Cx32, P2ry12, THIK-1 and Hv1. (Kv1 and BK were on this list for the first fit; the refit below adds them to the model.)

### Temperature

Our kinetics correspond to about 36 °C. The physiological-temperature set has at least 10 cells for four families: IT (42), ET (12), Pvalb (10) and Sst (110). These four families use those cells as targets.

Vip and Lamp5 were recorded only at room temperature. Their targets are the room-temperature values, shifted by the median change seen in the four families that have both:

| Feature | Shift applied |
|---|---|
| Rest | +0.2 mV |
| Input resistance | ×0.64 |
| Time constant | ×0.69 |
| Rheobase | ×1.83 |
| Max APs | ×1.40 |
| AP threshold | +6.2 mV |
| AP width | ×0.60 |
| AHP | −3.4 mV |

### Protocol alignment

The Scala features come from 600 ms current steps. The fit therefore runs `ephys_batch` with `step_ms=600` and converts its output to their definitions (`cell_atlas.to_scala`):

- sag is reported as peak deflection divided by steady deflection;
- max APs are counted over the 600 ms step.

Scala's ISI adaptation index is a different quantity from ours, so it is reported but not fitted.

## Stage 2, first fit: one fitted cell per family

**What was fitted.** Each family starts from a base cell: `neuron_E` for IT and ET, `neuron_I` for Pvalb, Sst, Vip and Lamp5. On top of that base, 14 parameters are fitted:
- each of 11 channel levels, scaled by 2^x;
- membrane area;
- kinetic rate;
- spike-threshold offset.

**Loss.** The loss has two terms:
- squared z-scores of 9 features against the family median, with scale = IQR/1.35 and a floor;
- a gene prior (weight 0.5 per part) that pulls each level towards the family's Allen expression. The expression is taken relative to the mean of IT and ET for excitatory cells, or relative to Pvalb for interneurons, in log2 with a 50 CPM pseudocount, clipped at ±2.

**Search.** An evolution strategy ran for 20 generations with 12 candidates per family, so 1,440 cells in total. It took 15 minutes on Frank's 4 CPUs.

Best loss per family:

| Family | IT | ET | Pvalb | Sst | Vip | Lamp5 |
|---|---:|---:|---:|---:|---:|---:|
| Loss | 102.3 | 21.5 | 36.9 | 53.1 | 48.4 | 47.8 |

### Misfit of the best cell (z-score, model − target; capped at ±10)

| Family | Rest | R_in | τ | Sag | Rheobase | Max APs | AP threshold | AP width | Fast AHP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IT | −0.2 | 0.7 | 0.5 | 0.5 | 0.0 | −0.4 | −0.3 | −0.1 | **−10** |
| ET | −0.7 | 1.8 | −0.6 | −0.3 | −0.3 | −1.4 | −0.9 | 1.5 | −1.0 |
| Pvalb | −1.9 | −0.1 | 0.4 | −0.8 | −1.2 | 0.6 | **−3.7** | −1.4 | −0.9 |
| Sst | −1.3 | −0.5 | 0.4 | −1.2 | −1.0 | 1.6 | **−3.8** | 0.2 | **−5.1** |
| Vip | **−2.9** | 0.6 | 2.4 | −0.9 | 0.9 | 0.9 | **−3.2** | 0.9 | −2.4 |
| Lamp5 | **−3.8** | −1.0 | 2.2 | 0.2 | 0.7 | 1.4 | −0.8 | −2.0 | −1.6 |

How the residual splits across features:

| Feature | Share of the total squared residual |
|---|---:|
| Fast AHP | 55% |
| AP threshold | 16% |
| Rest | 12% |
| Everything else | 17% |

**ET fits within 2 IQR-units on every feature.** IT fits on everything except the AHP.

### The misses are not definitional

The fitted cells were rerun at rheobase + 20 pA, and the trough and threshold were measured the way Allen's pipeline does:
- the trough is the minimum within 5 ms of the peak;
- the threshold is the voltage where dV/dt first reaches 5% of its maximum upstroke.

These Allen-style numbers moved by only 3–5 mV against ours. The fast AHP is still −61 mV for IT (target −8) and −42 mV for Sst (target −13).

### What the fits imply is missing

- **Repolarization overshoots.** In the model, only Kdr and Kv3 repolarize the spike, and they share their voltage offset with Nav. A cell that reaches IT's threshold therefore falls to about −86 mV after each spike. Real pyramidal cells repolarize with BK channels (*Kcnma1*, about 250 CPM in IT and ET) and Kv1 (*Kcna1/2*) alongside Kdr. Both parts are on the missing list. A Kdr whose voltage dependence is separate from Nav would also help.
- **The interneuron threshold is 16–29 mV too low, and rest is too negative.** The fit cannot raise the threshold of Pvalb, Sst or Vip without hyperpolarizing rest or killing the spike. That is the signature of Kv1 (D-type) current, which raises threshold near rest. Pvalb has the highest Kv1 expression of any type in the Allen data (about 370 CPM). The difference between the Nav1.1 and Nav1.6 subtypes is the other candidate.
- **The fit works against the genes in a few places.** These are shown in panel b of the figure:
  - Pvalb's Kv3 is cut 4× even though Pvalb is the reference for Kv3, and its K2P is raised 13×;
  - ET's and Vip's Kdr are cut 8–11×;
  - Lamp5's HCN and Kir2 are raised 8×.
  
  Each of these is the fit compensating for a missing part, not a statement about the cell.
- **Vip's best cell barely spikes.** Its peak is about +4 mV, against a target amplitude of about 75 mV, because the fit cut Nav 13× to get rest and threshold close.

### Caveats

- **Thin samples.** The targets for Pvalb (10 cells) and ET (12 cells) rest on few physiological-temperature cells.
- **Shifted targets.** The Vip and Lamp5 targets are shifted estimates, not recordings at 36 °C.
- **Single compartment.** The fit uses one compartment. Rest, input resistance and τ will move once dendrites are added (stage 1).
- **One run.** This is one evolution-strategy run per family with a modest budget. The IT loss is dominated by the capped AHP term, so its other parameters are only loosely pinned.

## Stage 2, refit: Kv1, BK and a separate Kdr offset

Three additions to `cell_model`. Each is off by default, so every earlier study is unchanged (full test suite passes):

- **Kv1** (`kv1`, *Kcna1/2*): D-type K⁺ with Golomb et al. 2007 kinetics, a³b, with fast activation (2 ms) and slow inactivation (150 ms).
- **BK** (`bk`, *Kcnma1*): Ca²⁺- and voltage-gated K⁺. Its half-activation falls 40 mV per decade of Ca²⁺. The Ca²⁺ it sees is the bulk near-membrane Ca²⁺ plus a nanodomain term that follows Cav opening (about 2 µM with every Cav open).
  - A first version saw only the bulk Ca²⁺, which barely rises per spike, and BK did almost nothing.
  - With the nanodomain term, BK narrows the IT spike from 1.03 to 0.88 ms.
- **Kdr offset** (`Profile.vt_k`): Kdr's voltage offset, separate from Nav's `vt`. The default is the same value.

The fit now has 17 parameters: 13 channel levels, area, kinetic rate, `vt` and `vt_k`. Kv1 and BK start at level 0.25 and have their own gene priors. It ran for 25 generations: 1,800 cells, 21 minutes on Frank's 4 CPUs.

| Family | IT | ET | Pvalb | Sst | Vip | Lamp5 |
|---|---:|---:|---:|---:|---:|---:|
| First fit (20 generations) | 102.3 | 21.5 | 36.9 | 53.1 | 48.4 | 47.8 |
| Refit at generation 20 (same budget) | 26.1 | 28.5 | 28.8 | 25.3 | 28.2 | 35.9 |
| Refit at generation 25 | 23.7 | 22.5 | 24.9 | 22.8 | 25.5 | 30.0 |

### Misfit of the best cell after the refit (z-score)

| Family | Rest | R_in | τ | Sag | Rheobase | Max APs | AP threshold | AP width | Fast AHP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IT | −0.9 | 0.4 | 0.9 | −0.3 | 0.6 | 0.1 | −2.0 | −0.4 | −2.2 |
| ET | −1.8 | −0.0 | −0.6 | 0.8 | −0.3 | −0.3 | −2.5 | −0.1 | −2.2 |
| Pvalb | −1.2 | −0.5 | 0.3 | −0.3 | −0.5 | −0.1 | −2.7 | −0.5 | −0.5 |
| Sst | −0.1 | −1.5 | −0.0 | −1.0 | −0.0 | 1.0 | −1.4 | −0.1 | −1.9 |
| Vip | −0.0 | −1.5 | 1.5 | 0.3 | 0.1 | −0.0 | −2.2 | −1.2 | −1.1 |
| Lamp5 | −1.3 | −0.6 | 1.1 | −0.5 | 0.0 | −0.0 | −2.7 | 0.8 | −1.1 |

Every feature in every family now lies within 2.7 IQR-units.

- **The fast AHP is fixed.** IT's AHP is now −13.7 mV against a target of −8.1 (it was −58). Sst's is −21.7 against −12.7 (it was −37).
- **The Kdr offset did most of it.** All six families moved Kdr 6–15 mV to the right of Nav (`vt_k − vt` from +6.3 to +14.9 mV), and cut its level 1.7–7×. With that shift Kdr closes quickly at the trough instead of dragging the cell towards E_K.
- **BK and Kv1 played small parts.** Both settled at low levels (0.06–0.32).
  - BK stayed at or below its gene prior, and was pushed 1.7 log₂ under it in IT.
  - Kv1 stayed near its prior: within about ±0.6 log₂, except Lamp5 at +1.1.
  - So in this single compartment the AHP fix is Kdr's voltage range, not a new channel.
  - The interneuron threshold improved through the Kdr offset and `vt`, not through Kv1.
- **The AP threshold is now the largest remaining miss.** It is 45% of the residual, too low in every family by 1.4–2.7 IQR-units (8–21 mV; the most in Pvalb and Lamp5). In real cells the spike starts in the axon initial segment, and the somatic "threshold" reflects that. One compartment can't show it, so this is the job for stage 1 (adding an axon).
- **The fit still works against the genes in places.** These are shown in panel b of the figure:
  - Kdr is 1.8–3.6 log₂ under its prior in five families (Pvalb −0.7);
  - Kv3 is 2.0–2.9 log₂ under its prior in IT, Pvalb, Sst and Vip;
  - Cl⁻ leak and K2P are raised in Pvalb.
  
  These are the next things to check. Our Kv3 and Kdr reference densities may be too high, or the leak may be standing in for the missing dendrite.

## Stage 1: soma, axon initial segment and two dendrites

Each cell now has four compartments, in `src/proto_consciousness/compartments.py`:
- a soma;
- an axon initial segment (AIS);
- for pyramidal cells (IT, ET), a basal and an apical dendrite, both on the soma;
- for interneurons, a proximal and a distal half of the dendritic tree.

**Geometry is fixed per family** from the medians of Scala's traced cells (34 to 154 cells per family): soma radius, total and apical dendrite length, mean neurite radius, stems, maximum path distance, and AIS radius where it was traced. Tracing doesn't give everything, so these are stated choices, documented in the module:
- axial resistivity 150 Ω·cm;
- AIS 40 µm long, 0.5 µm radius where untraced;
- spines double the pyramidal dendritic membrane;
- stems are twice the mean neurite radius;
- the apical trunk radius is 1 µm.

**Channels are distributed by compartment:**
- AIS Nav is 10× the soma's, and AIS Kv1 10× (Kole et al. 2007, 2008);
- AIS Kv7 is 3×;
- dendrites carry 0.2–0.3× of the soma's Nav and K⁺;
- apical HCN is 3× (Magee 1998).

**The fit** uses the same 13 channel levels and gene prior as before, plus five extras: kinetic rate, Nav offset, Kdr offset, one factor on every dendritic coupling, and one on AIS Nav density. Membrane area is no longer fitted. 25 generations took 30 minutes on Frank.

**Checks:**
- A soma-only cell matches `cell_model` to within about 2 mV at rest (ion concentrations are held fixed here) and 1.5% on input resistance.
- The tree solver gives the analytic input resistance of a passive four-compartment cell to within 1%.
- In the base cells, the spike crosses 0 mV in the AIS 0.1–0.3 ms before the soma.

| Family | IT | ET | Pvalb | Sst | Vip | Lamp5 |
|---|---:|---:|---:|---:|---:|---:|
| Loss, single compartment (refit) | 23.7 | 22.5 | 24.9 | 22.8 | 25.5 | 30.0 |
| Loss, stage 1 | 21.8 | 10.8 | 14.7 | 8.0 | 12.1 | 11.3 |

### Misfit of the best stage 1 cell (z-score)

| Family | Rest | R_in | τ | Sag | Rheobase | Max APs | AP threshold | AP width | Fast AHP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IT | −0.9 | 0.8 | −1.4 | 1.6 | 1.3 | 1.1 | −1.3 | −1.0 | −1.3 |
| ET | 0.2 | 0.9 | −0.7 | −0.4 | 0.3 | 0.5 | −1.2 | 0.4 | −0.3 |
| Pvalb | −0.4 | 0.3 | 0.3 | −0.4 | 0.2 | 0.3 | −1.4 | −1.4 | −0.3 |
| Sst | 0.5 | 0.2 | 0.4 | −1.1 | 0.5 | −0.1 | −0.6 | −0.1 | 0.0 |
| Vip | 0.7 | −0.6 | −0.1 | −0.4 | 0.1 | −1.0 | −0.8 | 0.2 | −0.2 |
| Lamp5 | 1.0 | 0.3 | −0.0 | −0.0 | −0.9 | −0.6 | −0.4 | −0.6 | −0.7 |

**Every feature in every family is now within 1.6 IQR-units**, against 2.7 for the single-compartment refit.

### The two questions

**Does the threshold miss go away?** Mostly. The somatic AP threshold is still lower than the atlas in every family, but the gap shrank in all six:

| Family | Atlas (mV) | One compartment (mV) | Stage 1 (mV) | Gap: before → after (mV) |
|---|---:|---:|---:|---:|
| IT | −26.9 | −36.3 | −33.2 | 9.4 → 6.3 |
| ET | −34.4 | −45.8 | −40.1 | 11.4 → 5.7 |
| Pvalb | −29.6 | −50.8 | −40.4 | 21.2 → 10.8 |
| Sst | −37.6 | −45.2 | −40.5 | 7.6 → 2.9 |
| Vip | −31.6 | −42.9 | −35.4 | 11.3 → 3.8 |
| Lamp5 | −24.2 | −39.9 | −26.6 | 15.7 → 2.4 |

The threshold is now only 21% of the residual. PV keeps the largest gap; its fit also moved Kdr 8 mV *left* of Nav, unlike the other five families.

**Do the Kdr and Kv3 cuts go away?** Mostly. Below, "fitted − gene prior" in log₂ units:

| Family | Kdr: 1 compartment → stage 1 | Kv3: 1 compartment → stage 1 |
|---|---:|---:|
| IT | −2.8 → −0.3 | −2.1 → +0.4 |
| ET | −1.8 → −0.4 | −0.8 → −1.0 |
| Pvalb | −0.7 → −1.1 | −2.9 → −0.2 |
| Sst | −3.4 → −1.4 | −2.4 → +0.1 |
| Vip | −3.6 → −1.6 | −2.0 → +0.6 |
| Lamp5 | −2.2 → −0.5 | −0.4 → −1.0 |

- The large Kv3 cuts (4–8×) in IT, Pvalb, Sst and Vip are gone.
- Kdr cuts shrank in five families, from 3.5–12× to at most 3×. Pvalb's grew a little, from 1.6× to 2.2×.
- Kv3 in ET and Lamp5 went from 1.3–1.7× under to about 2× under.
- Across all 13 parts, the mean |fitted − prior| fell from 1.05 to 0.83 log₂.

So most of what looked like "Kdr and Kv3 too strong" was the single compartment standing in for missing membrane.

### What still fights the genes

| Part | Family | Fitted − prior (log₂) |
|---|---|---:|
| Km (Kv7) | IT | +2.4 |
| Km (Kv7) | Vip | +2.2 |
| Km (Kv7) | Lamp5 | +2.6 |
| K2P | Pvalb | +3.5 |
| Cav | ET | +2.2 |
| NALCN | Vip | +2.1 |

Nav is also 0.5–2.0 log₂ under its prior everywhere.

- The Kv7 excess may belong in the AIS, where Kv7 is concentrated. Its AIS factor is fixed at 3× here.
- Pvalb's K2P excess is a leak standing in for something not yet modelled.

### Caveats

- **Thin and borrowed geometry.** Lamp5's dendritic coupling hit the top of its range (×8). Its traced neurite radius (0.24 µm) is probably too thin for the stems, and the same holds, less sharply, for ET and Vip (×4–5). Pyramidal AIS radius is assumed, not traced.
- **Fixed ions.** The compartment simulator holds ion concentrations fixed, so it is a model of the step protocol, not yet a tissue cell.
- **One run per family.** IT is still the worst fit (loss 21.8). Its sag and rheobase are the largest remaining terms.

## Next

1. **Use the fitted family cells in the tissue.** This means giving `Population` the four-compartment option, or a reduced two-compartment one, so the two-organism study can run atlas-matched IT, PV and SST cells.
2. **Free the AIS Kv7 factor and refit**, to test whether the Km excess moves into the AIS.
3. **Stage 3 (MAP-Elites).** Map which phenotypes this parts list can reach on each family's morphology.

# Atlas-matched cells in the two-organism tissue

**Question.** Do the two-organism tissue's results survive when its idealized neurons are replaced by cells fitted to the mouse motor-cortex atlas?

**The swap.**
- Every `neuron_E` becomes an IT cell.
- The 8 `neuron_I` per patch become 4 PV and 4 SST cells, alternating.

Everything else stays the same: astrocytes, progenitors, wiring rules, plasticity and the task.

`two_organism_study.configure("atlas")` switches the cell set. With `"base"` (the default), the tissue builds exactly as before; a test checks this.

**Short answer.** Yes, once two problems are fixed:
- the cells must not go into depolarization block;
- the drives must be re-tuned, because atlas cells need much more current.

Then, on held-out seeds:
- the atlas tissue remembers better (correct 0.65 / 0.90 / 0.73 vs 0.56 / 0.71 / 0.54);
- the beta-arm ordering is unchanged;
- ChatGPT's swap test still finds the memory in the synapses.

One result changes. Moving potassium nudged the memory toward the donor with base cells, but pushes it slightly away with atlas cells.

## The cells, and depolarization block

The first atlas cells came from the single-compartment refit with Kv1, BK and a separate Kdr offset (`docs/experiments/cell-atlas-stage0-2.md`). They fit the atlas step data well, but in the tissue the whole sheet locked up before the first cue arrived:
- IT cells sat near −12 mV with their Na⁺ channels inactivated;
- [K⁺]o climbed from 8.8 to 18 mM.

**The IT cell is in depolarization block.** It stops firing at 700 pA, or at 250 pA once [K⁺]o reaches 6 mM. Active tissue goes past 6 mM. The base `neuron_E` keeps firing under all of these conditions.

**Why.** The refit matched the shallow fast AHP by cutting Kdr about 7×, and that removed the cell's protection against block. Scala's step protocol never asks a cell to keep firing under strong drive or raised K⁺, so nothing in the fit penalized it.

**The fix:** `cell_atlas.BLOCK_GRID` adds five checks to the fit. Each is a 600 ms step at clamped [K⁺]o; a cell fails if it fires under 2 Hz in the last 200 ms.

| Check | Current | [K⁺]o |
|---|---|---|
| 1 | 700 pA | 3.5 mM |
| 2 | 1500 pA | 3.5 mM |
| 3 | 1.5× target rheobase | 6 mM |
| 4 | 3× target rheobase | 6 mM |
| 5 | 1.5× target rheobase | 9 mM |

- **The penalty:** each failed check adds 50 to the loss.
- **A narrower first try:** two checks only (1000 pA at normal K⁺, and 1.5× rheobase at 7 mM). It left cells that passed both but still blocked at 1500 pA, and at almost any drive at 9 mM.
- **The grid refit:** all six families pass all five checks.
- **The cost in atlas fit:**

| Family | Refit loss | Grid-refit loss |
|---|---:|---:|
| IT | 23.7 | 34.4 |
| PV | 24.9 | 28.5 |
| SST | 22.8 | 31.7 |

  The cost lands mostly on AHP depth and threshold.
- **The tissue result:** with these cells, the tissue sits at 1–3 Hz with [K⁺]o near 3 mM.
- **Still more fragile than the base cell:** at 9 mM, IT fires only at 250–400 pA and PV only near 250 pA. The base neuron fires up to 1500 pA there.

## Re-tuning the working-memory regime

The atlas cells need far more drive than the base cells:
- IT needs about 2× the base neuron's current density to fire;
- PV needs about 9× the base interneuron's.

So the drives and E↔I weights were re-tuned on calibration seeds 0–3 with `tools/atlas_wm_search.py`:

1. **Screen.** 60 random configs on untrained tissue with pre-wired assemblies, seeds 0–1.
2. **Trained runs.** The top 8 configs with real Hebbian training, seeds 0–3. No config both learned assemblies and remembered well:
   - the best memory (100% correct) came with assemblies that *weakened* during training;
   - the configs that built assemblies remembered worse (≤75% correct).
3. **Local refine.** 12 trained configs near those two candidates, seeds 0–1. The pick had to learn assemblies (ratio up ≥30%) and keep memory (≥75% correct); among those, the highest paired memory won. The winner: 100% correct, 6.2 Hz paired memory, assemblies ×1.56.
4. **Confirmation.** Training plus the distractor task, seeds 0–3.
   - The search scored only no-beta trials, so its beta strength (15.4) was never tested. With it, spatial beta failed (19% correct).
   - At the base tissue's `BETA_AMP` of 9: no beta 69%, global beta 94%, spatial beta 88%. Assemblies grew in all four seeds (4.1–4.3 → 5.9–7.2).

The resulting parameters are `two_organism_study.ATLAS_PARAMS`:

| Parameter | Base | Atlas |
|---|---:|---:|
| W_EE | 0.0203 | 0.0258 |
| W_EI | 0.025 | 0.0244 |
| W_IE | 0.035 | 0.0451 |
| I_BG (µA/cm²) | 0.189 | 0.230 |
| I_CUE | 2.11 | 5.11 |
| I_PROBE | 0.78 | 2.17 |
| I_TRAIN | 1.5 | 2.57 |
| BETA_AMP | 9 | 9 |

## Held-out results

Six held-out evaluation seeds (`--seeds eval`), three beta arms, each cell set with its own parameters. Run on one 4-core machine. Brackets are 95% intervals over seeds.

| Measure | Base cells | Atlas cells |
|---|---:|---:|
| Assembly strength, before → after training | 4.14 → 7.56 | 4.14 → 6.62 |
| Mean E rate in training (Hz) | 4.7 | 2.5 |
| **Correct, no beta** | 0.56 | 0.65 |
| **Correct, global beta** | 0.71 | 0.90 |
| **Correct, spatial beta** | 0.54 | 0.73 |
| Paired memory, no beta (Hz) | 1.56 [1.32, 1.77] | 5.06 [4.98, 5.13] |
| Paired memory, global beta (Hz) | 2.91 [2.54, 3.27] | 7.83 [6.97, 8.55] |
| Paired memory, spatial beta (Hz) | 2.45 [2.17, 2.70] | 6.86 [5.82, 7.92] |
| Distractor trace, no beta (Hz) | 2.26 | 5.89 |
| Peak [K⁺]o, spatial beta (mM) | 8.7 | 6.0 |

Paired contrasts on correct choices:

| Contrast | Base cells | Atlas cells |
|---|---:|---:|
| global − no beta | +0.15 [0.13, 0.19] | +0.25 [0.17, 0.33] |
| spatial − no beta | −0.02 [−0.15, 0.13] | +0.08 [−0.02, 0.17] |
| spatial − global | −0.17 [−0.29, −0.02] | −0.17 [−0.21, −0.13] |

What this shows:
- **The atlas tissue remembers better on unseen seeds.** It is right more often in every arm. The base tissue's held-out numbers match Neon's earlier run (0.50 / 0.69 / 0.56).
- **The beta story is the same with either cell set.** Global beta helps; spatial beta is no better than no beta and worse than global. So that finding does not depend on the cell model.
- **The Hz numbers are not comparable across cell sets.** The atlas tissue gets a 2.4× stronger cue and a 2.8× stronger probe, so its larger paired memory partly reflects stronger drive. Compare the correct fractions instead.
- **The atlas tissue runs cooler.** E cells fire about half as fast in training and [K⁺]o peaks lower (6.0 vs 8.7 mM), so it stays clear of the block regime described above.
- **But the distractor leaves a stronger trace with atlas cells** (5.9 vs 2.3 Hz with no beta), and the atlas assemblies grow less in training.

## ChatGPT's swap test, both cell sets

Same design as `assembly-lag-study.md`, `instant` arm only. Each trial copies one state from a tissue holding a different item (the donor) into a tissue holding the original item, then probes. Dev seeds 40100–40103 plus held-out seeds 40200–40207, 64 trials per swap. The shift is donor-minus-original response change, mean with 95% interval over the 8 held-out seeds.

| Swap | Base: shift (Hz) | Base: original / donor recalls | Atlas: shift (Hz) | Atlas: original / donor recalls |
|---|---:|---:|---:|---:|
| none (native) | 0 | 22 / 2 | 0 | 45 / 0 |
| sham | 0 | 22 / 2 | 0 | 45 / 0 |
| synaptic | +5.31 [4.79, 5.78] | 0 / 32 | +13.94 [13.31, 14.58] | 0 / 48 |
| potassium | +0.66 [0.48, 0.84] | 25 / 4 | **−1.06 [−1.34, −0.77]** | 52 / 0 |
| both | +6.02 [5.53, 6.47] | 0 / 40 | +12.83 [12.21, 13.44] | 0 / 44 |

| Contrast | Base | Atlas |
|---|---:|---:|
| potassium added on top of synaptic (Hz) | +0.71 [0.49, 0.94] | −1.11 [−1.23, −0.98] |
| interaction (Hz) | +0.05 [−0.25, 0.34] | −0.05 [−0.32, 0.23] |
| item decodable from synapses before the swap | 0.95 | 0.94 |
| item decodable from [K⁺]o before the swap | 0.91 | 0.98 |
| instant-recall accuracy, no swap | 0.34 | 0.70 |

What this shows:
- **Base cells reproduce ChatGPT's result.** His run gave synaptic 0/33 at +5.24 Hz, potassium 21/5 at +0.87 Hz, both 0/37 at +5.97 Hz. The small differences fit the seeded-jitter fix in #41, which changed the tissue draws.
- **The synapses hold the memory with either cell set.** After a synaptic swap the tissue recalls the donor item in 32 of 64 trials (base) and 48 of 64 (atlas), and the original item in none. With atlas cells the shift is 2.6× bigger.
- **Potassium carries the item but does not store it.** [K⁺]o decodes the item almost perfectly (0.98 with atlas cells), yet moving it does not move the memory.
- **With atlas cells, potassium pushes the wrong way.** Moving the donor's [K⁺]o pattern shifts the response *away* from the donor and raises recall of the original item (45 → 52 of 64). With base cells it gave a small push toward the donor. So the "potassium as a small helper" result depends on the cell model.
- A possible reason, not yet tested: the atlas cells fire less in high [K⁺]o (see the block section). The donor's potassium sits over the donor's own assembly, so it may dampen that assembly. Testing this means rerunning the potassium swap with K⁺ coupling to the neurons switched off.
- **Swaps don't interact.** The interaction term is near zero in both: synaptic and potassium effects add.

Results data: `atlas-cells-in-tissue-results.json.gz` holds the held-out summaries, latent-geometry readouts, and both swap analyses (rounded to 5 significant figures).

## Reproduce

```sh
PYTHONPATH=src python -m proto_consciousness.two_organism_study --seeds eval --cells base --arms no_beta,global_beta,spatial_beta --workers 4 --out heldout-base.json.gz
PYTHONPATH=src python -m proto_consciousness.two_organism_study --seeds eval --cells atlas --arms no_beta,global_beta,spatial_beta --workers 4 --out heldout-atlas.json.gz
PYTHONPATH=src python -m proto_consciousness.assembly_lag_study swaps-base --cells base --arms instant --workers 4
PYTHONPATH=src python -m proto_consciousness.assembly_lag_study swaps-atlas --cells atlas --arms instant --workers 4
PYTHONPATH=src python -m proto_consciousness.assembly_lag_analysis swaps-base swaps-base.json --swaps-only
PYTHONPATH=src python -m proto_consciousness.assembly_lag_analysis swaps-atlas swaps-atlas.json --swaps-only
```

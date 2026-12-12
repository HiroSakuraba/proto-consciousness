"""Matching the cell model to the mouse motor-cortex atlas (stages 0 and 2 of the atlas plan).

Stage 0 (reference): for every part of ``cell_model`` (and the parts the model still lacks)
list its genes, and read three things from the public data:

* expression of those genes per Patch-seq family (Scala et al. 2021, mouse MOp, exon CPM);
* expression per subclass in the Allen whole-cortex 10x taxonomy (trimmed means of
  log2(CPM + 1), converted back to CPM before a part's genes are summed), which also covers
  the non-neuronal types (astrocyte, oligodendrocyte, OPC, microglia);
* electrophysiology per Patch-seq family: median and quartiles of the Scala features.

Our kinetics are close to 36 °C. Scala recorded most cells at room temperature and a smaller
set (185 cells) at physiological temperature. ``fit_targets`` uses the physiological set where
a family has at least ``min_n`` cells there; otherwise it shifts the room-temperature numbers by
the median room -> physiological change of the families that have both (additive for voltages,
multiplicative for the rest).

Stage 2 (fit): each family's cell is its base cell (``NEURON_E`` for IT/ET, ``NEURON_I`` for the
interneurons) with every channel level scaled by 2**x, plus membrane area, kinetic rate and spike
threshold offset. ``make_profile`` builds it, ``to_scala`` converts ``ephys_batch`` output to
Scala's feature definitions (600 ms steps, sag as peak/steady deflection), and ``fit_loss``
scores it: squared z-scores against the family's targets (scale = IQR/1.35 with a floor) plus a
gene prior that pulls each part's level towards the family's relative expression in the atlas.

The data are not shipped. Point ``AtlasPaths`` at a copy of the berenslab ``mini-atlas``
repository and the Allen ``trimmed_means.csv`` (see the atlas plan for download links).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import cell_model as cm

# ---------------------------------------------------------------------------
# Parts list -> genes
# ---------------------------------------------------------------------------

PART_GENES = {
    "nav": ["Scn1a", "Scn2a", "Scn8a"], "kdr": ["Kcnb1", "Kcnb2"], "kv3": ["Kcnc1", "Kcnc2"],
    "km": ["Kcnq2", "Kcnq3", "Kcnq5"], "hcn": ["Hcn1", "Hcn2"],
    "cav": ["Cacna1a", "Cacna1b", "Cacna1c", "Cacna1d", "Cacna1e"], "sk": ["Kcnn1", "Kcnn2", "Kcnn3"],
    "kir2": ["Kcnj2", "Kcnj4"], "kir41": ["Kcnj10"], "k2p": ["Kcnk1", "Kcnk2", "Kcnk3", "Kcnk9"],
    "nalcn": ["Nalcn"], "clleak": ["Clcn2"], "pump": ["Atp1a1", "Atp1a2", "Atp1a3"],
    "eaat": ["Slc1a2", "Slc1a3"], "cx36": ["Gjd2"], "cx43": ["Gja1"],
    "ampa": ["Gria1", "Gria2", "Gria3", "Gria4"], "nmda": ["Grin1", "Grin2a", "Grin2b"],
    "gabaa": ["Gabra1", "Gabra2", "Gabra3", "Gabra4", "Gabra5"],
    "glycol": ["Pfkfb3", "Ldha", "Slc16a3"], "oxphos": ["Cox4i1", "Slc16a7"],
    "kv1": ["Kcna1", "Kcna2"], "bk": ["Kcnma1"],
}

# Parts the model does not have yet, by the genes that would mark them.
MISSING_GENES = {
    "T-type Ca": ["Cacna1g", "Cacna1h", "Cacna1i"],
    "Kv4 A-type": ["Kcnd2", "Kcnd3"], "NKCC1": ["Slc12a2"], "KCC2": ["Slc12a5"],
    "Aqp4": ["Aqp4"], "Glul": ["Glul"], "myelin": ["Mbp", "Plp1"], "Cx47/Cx32": ["Gjc2", "Gjb1"],
    "P2ry12": ["P2ry12"], "THIK-1": ["Kcnk13"], "Hv1": ["Hvcn1"],
}

ALL_GROUPS = {**PART_GENES, **MISSING_GENES}
ALL_GENES = sorted({g for genes in ALL_GROUPS.values() for g in genes})

# Scala feature column -> our short name
SCALA_FEATURES = {
    "Resting membrane potential (mV)": "rest_mV", "Input resistance (MOhm)": "input_resistance_MOhm",
    "Membrane time constant (ms)": "tau_ms", "Sag ratio": "sag", "Rheobase (pA)": "rheobase_pA",
    "Max number of APs": "max_aps_600ms", "AP threshold (mV)": "ap_threshold_mV",
    "AP width (ms)": "ap_width_ms", "Afterhyperpolarization (mV)": "ahp_mV",
    "AP amplitude (mV)": "ap_amplitude_mV", "ISI adaptation index": "isi_adaptation",
}
VOLTAGE_FEATURES = {"rest_mV", "ap_threshold_mV", "ahp_mV"}

# Allen cluster label -> subclass used here (cortex only; hippocampal clusters dropped)
_SUBCLASS_KEYS = [
    ("Astro", "Astro"), ("Oligo", "Oligo"), ("OPC", "OPC"), ("Micro", "Micro-PVM"), ("Endo", "Endo"),
    ("VLMC", "VLMC"), ("Peri", "Peri"), ("SMC", "SMC"), ("Pvalb", "Pvalb"), ("Sst", "Sst"),
    ("Vip", "Vip"), ("Lamp5", "Lamp5"), ("Sncg", "Sncg"), ("L2/3 IT", "IT"), ("L4/5 IT", "IT"),
    ("L5 IT", "IT"), ("L6 IT", "IT"), ("L5 PT", "ET"), ("L6 CT", "CT"), ("NP", "NP"), ("L6b", "L6b"),
]
_HIPPOCAMPAL = re.compile(r"HPF|CA\d|DG|ENT|PAR|POST|PRE|SUB|ProS|HATA|TPE|PPP|RSP|ACA|Car3|CR|Ntng1|Mossy")


def allen_subclass(label: str) -> str | None:
    if _HIPPOCAMPAL.search(label):
        return None
    s = re.sub(r"^\d+_", "", label)
    for key, name in _SUBCLASS_KEYS:
        if key in s:
            return name
    return None


@dataclass(frozen=True)
class AtlasPaths:
    mini_atlas: Path            # clone of github.com/berenslab/mini-atlas
    allen_trimmed_means: Path   # Allen mouse cortex + hippocampus 10x trimmed_means.csv

    @property
    def data(self) -> Path:
        return Path(self.mini_atlas) / "data"


# ---------------------------------------------------------------------------
# Stage 0: reference tables
# ---------------------------------------------------------------------------

def _pd():
    import pandas as pd  # pandas is only needed for the reference tables
    return pd


def group_expression(cpm, groups) -> "object":
    """Median over cells (columns of ``cpm``) of each part's summed CPM, per group label."""
    pd = _pd()
    rows = {}
    for name, cols in groups.groupby(groups).groups.items():
        c = cpm[[x for x in cols if x in cpm.columns]]
        r = {}
        for part, genes in ALL_GROUPS.items():
            gg = [g for g in genes if g in c.index]
            r[part] = float(c.loc[gg].sum(axis=0).median()) if gg else np.nan
        r["n"] = c.shape[1]
        rows[name] = r
    return pd.DataFrame(rows).T


def patchseq_part_expression(paths: AtlasPaths):
    """Per-family part expression (CPM) from Scala et al. exon counts; low-quality cells dropped."""
    pd = _pd()
    meta = pd.read_csv(paths.data / "m1_patchseq_meta_data.csv", sep="\t")
    meta = meta[meta["RNA family"] != "low quality"]
    counts = pd.read_csv(paths.data / "m1_patchseq_exon_counts.csv.gz", index_col=0)
    lib = counts.sum(axis=0)
    cpm = counts.loc[[g for g in ALL_GENES if g in counts.index]].div(lib, axis=1) * 1e6
    fam = meta.set_index("Cell")["RNA family"]
    fam = fam[fam.index.isin(cpm.columns)]
    return group_expression(cpm[fam.index], fam)


def allen_part_expression(paths: AtlasPaths):
    """Per-subclass part expression (CPM, median over clusters) from Allen trimmed means."""
    pd = _pd()
    tm = pd.read_csv(paths.allen_trimmed_means, index_col=0)
    tm = tm.loc[[g for g in ALL_GENES if g in tm.index]]
    lin = 2.0 ** tm.clip(lower=0) - 1.0              # log2(CPM + 1) -> CPM
    sub = {c: allen_subclass(c) for c in lin.columns}
    keep = [c for c, s in sub.items() if s]
    return group_expression(lin[keep], pd.Series({c: sub[c] for c in keep}))


def ephys_targets(paths: AtlasPaths):
    """Median and quartiles of every Scala feature per family, at both temperatures."""
    pd = _pd()
    out = []
    for temp, stem in (("room", "m1_patchseq"), ("physiological", "m1_patchseq_phys_temp")):
        meta = pd.read_csv(paths.data / f"{stem}_meta_data.csv", sep="\t")
        ef = pd.read_csv(paths.data / f"{stem}_ephys_features.csv").rename(columns={"cell id": "Cell"})
        ef = ef.merge(meta[["Cell", "RNA family"]], on="Cell")
        ef = ef[ef["RNA family"] != "low quality"]
        for fam, g in ef.groupby("RNA family"):
            for col, short in SCALA_FEATURES.items():
                v = g[col].replace([np.inf, -np.inf], np.nan).dropna()
                out.append({"family": fam, "temperature": temp, "feature": short, "n": len(v),
                            "median": v.median(), "q25": v.quantile(0.25), "q75": v.quantile(0.75)})
    return pd.DataFrame(out)


def temperature_shift(targets, families=("IT", "ET", "Pvalb", "Sst"), min_n: int = 10) -> dict:
    """Median room -> physiological change per feature over families recorded at both."""
    med = targets.pivot_table(index=["family", "feature"], columns="temperature", values="median")
    n = targets.pivot_table(index=["family", "feature"], columns="temperature", values="n")
    both = [f for f in families if f in n.index.get_level_values(0) and n.loc[f]["physiological"].min() >= min_n]
    shift = {}
    for feat in SCALA_FEATURES.values():
        vals = []
        for f in both:
            r, p = med.loc[(f, feat), "room"], med.loc[(f, feat), "physiological"]
            vals.append(p - r if feat in VOLTAGE_FEATURES else p / r)
        shift[feat] = float(np.median(vals))
    return {"families": both, "shift": shift}


def fit_targets(targets, families=("IT", "ET", "Pvalb", "Sst", "Vip", "Lamp5"), min_n: int = 10):
    """36 °C targets per family: physiological data where n >= min_n, else shifted room data."""
    pd = _pd()
    ts = temperature_shift(targets, min_n=min_n)
    rows = []
    for fam in families:
        for feat in SCALA_FEATURES.values():
            g = targets[(targets.family == fam) & (targets.feature == feat)]
            if fam in ts["families"]:
                r = g[g.temperature == "physiological"].iloc[0]
                med, q25, q75, src = r["median"], r.q25, r.q75, "physiological"
            else:
                r = g[g.temperature == "room"].iloc[0]
                c = ts["shift"][feat]
                if feat in VOLTAGE_FEATURES:
                    med, q25, q75 = r["median"] + c, r.q25 + c, r.q75 + c
                else:
                    med, q25, q75 = r["median"] * c, r.q25 * c, r.q75 * c
                src = "room, shifted"
            rows.append({"family": fam, "feature": feat, "median": med, "q25": q25, "q75": q75,
                         "source": src, "n": int(r.n)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stage 2: candidate cells and their score
# ---------------------------------------------------------------------------

FIT_PARTS = ("nav", "kdr", "kv3", "km", "hcn", "cav", "sk", "kir2", "k2p", "nalcn", "clleak", "kv1", "bk")
FIT_EXTRA = ("area", "kin", "vt", "vt_k")
ABSENT_START = 0.25   # starting level of a fitted part that the base cell lacks (kv1, bk)
FAMILY_BASE = {"IT": "E", "ET": "E", "Pvalb": "I", "Sst": "I", "Vip": "I", "Lamp5": "I"}
FIT_FEATURES = ("rest_mV", "input_resistance_MOhm", "tau_ms", "sag", "rheobase_pA", "max_aps_600ms",
                "ap_threshold_mV", "ap_width_ms", "ahp_mV")
# lower bound on a feature's scale: absolute for voltages and sag/width, relative for the rest
SCALE_FLOOR = {"rest_mV": 2.0, "input_resistance_MOhm": 0.15, "tau_ms": 0.15, "sag": 0.03,
               "rheobase_pA": 0.15, "max_aps_600ms": 0.15, "ap_threshold_mV": 2.0,
               "ap_width_ms": 0.08, "ahp_mV": 2.0}
RELATIVE_FLOOR = {"input_resistance_MOhm", "tau_ms", "rheobase_pA", "max_aps_600ms"}
X_LOW = np.r_[[-4.0] * len(FIT_PARTS), -2.0, -1.5, -15.0, -15.0]
EXTRA_SCALE = np.r_[1.0, 1.0, 8.0, 8.0]   # prior scale of the extras (log2, log2, mV, mV)
X_HIGH = -X_LOW
STEP_MS, SETTLE_MS = 600.0, 1000.0   # Scala's step length


def base_profile(family: str) -> cm.Profile:
    return cm.NEURON_E if FAMILY_BASE[family] == "E" else cm.NEURON_I


def make_profile(family: str, x) -> cm.Profile:
    """Base cell with part levels x 2**x[i] (a part the base lacks starts at ``ABSENT_START``),
    area x 2**x[n], kinetics x 2**x[n+1], V_T + x[n+2] mV and Kdr's offset V_T + x[n+2] + x[n+3]."""
    b = base_profile(family)
    expr = dict(b.expr)
    for i, p in enumerate(FIT_PARTS):
        start = b.expr.get(p, 0.0)
        expr[p] = (start if start > 0 else ABSENT_START) * 2.0 ** float(x[i])
    n = len(FIT_PARTS)
    vt = b.vt + float(x[n + 2])
    return replace(b, name=family, expr=expr, area_cm2=b.area_cm2 * 2.0 ** float(x[n]),
                   kin=b.kin * 2.0 ** float(x[n + 1]), vt=vt, vt_k=vt + float(x[n + 3]))


def to_scala(f: dict) -> dict:
    """``ephys_batch`` features in Scala's definitions (run with step_ms=600)."""
    sr = f["sag_ratio"]
    return {"rest_mV": f["rest_mV"], "input_resistance_MOhm": f["input_resistance_MOhm"], "tau_ms": f["tau_ms"],
            "sag": 1.0 / (1.0 - sr) if sr < 1 else float("nan"), "rheobase_pA": f["rheobase_pA"],
            "max_aps_600ms": f["max_rate_Hz"] * STEP_MS / 1000.0, "ap_threshold_mV": f["ap_threshold_mV"],
            "ap_width_ms": f["ap_halfwidth_ms"], "ahp_mV": f["ahp_mV"], "isi_adaptation": f["adaptation_index"]}


def target_scales(fit_tgt, family: str) -> dict:
    t = fit_tgt[fit_tgt.family == family].set_index("feature")
    out = {}
    for k in FIT_FEATURES:
        m = float(t.loc[k, "median"])
        floor = SCALE_FLOOR[k] * (abs(m) if k in RELATIVE_FLOOR else 1.0)
        out[k] = (m, max((float(t.loc[k, "q75"]) - float(t.loc[k, "q25"])) / 1.35, floor))
    return out


def gene_prior(allen, family: str, pseudo: float = 50.0, clip: float = 2.0) -> np.ndarray:
    """log2 expression of each fitted part relative to the base cell's reference type
    (mean of IT and ET for excitatory cells, Pvalb for interneurons)."""
    parts = list(FIT_PARTS)
    ref = allen.loc[["IT", "ET"], parts].mean() if FAMILY_BASE[family] == "E" else allen.loc["Pvalb", parts]
    return np.clip(np.log2((allen.loc[family, parts] + pseudo) / (ref + pseudo)).to_numpy(float), -clip, clip)


def z_scores(feat: dict, scales: dict) -> dict:
    z = {}
    for k in FIT_FEATURES:
        v = feat.get(k)
        m, s = scales[k]
        bad = v is None or not np.isfinite(v) or (k == "input_resistance_MOhm" and v <= 0)
        z[k] = 10.0 if bad else float(np.clip((v - m) / s, -10.0, 10.0))
    return z


BLOCK_PENALTY = 50.0        # loss added per failed check in BLOCK_GRID


def fit_loss(feat: dict, scales: dict, x, prior: np.ndarray, prior_weight: float = 0.5,
             extra_scale: np.ndarray = EXTRA_SCALE) -> float:
    x = np.asarray(x, float)
    n = len(FIT_PARTS)
    pr = prior_weight * float(np.sum((x[:n] - prior) ** 2)) + 0.1 * float(np.sum((x[n:] / extra_scale) ** 2))
    block = BLOCK_PENALTY * sum(bool(feat.get(k, False)) for k in BLOCK_CHECKS)
    return sum(v * v for v in z_scores(feat, scales).values()) + pr + block


def evaluate(families, xs, ctx=None) -> list[dict]:
    """Step protocol for many candidates in one population; Scala-feature dicts in order."""
    profs = [make_profile(f, x) for f, x in zip(families, xs)]
    return [to_scala(f) for f in cm.ephys_batch([(p, None) for p in profs], step_ms=STEP_MS, settle_ms=SETTLE_MS)]


# ---------------------------------------------------------------------------
# Depolarization-block checks
# ---------------------------------------------------------------------------
# The step protocol never asks a cell to keep firing under strong drive or raised [K+]o, and a fit
# can trade that away: the stage 2 refit's IT cell stops firing at 700 pA, or at 250 pA in 6 mM
# K+, and an active tissue reaches 7-9 mM. Each check is a 600 ms step at a clamped [K+]o; the
# cell fails it when it fires under 2 Hz in the last 200 ms. A check's current is either absolute
# (pA) or a multiple of the family's target rheobase. The base neuron_E passes every check.

BLOCK_GRID = (("abs", 700.0, 3.5), ("abs", 1500.0, 3.5), ("rheo", 1.5, 6.0), ("rheo", 3.0, 6.0),
              ("rheo", 1.5, 9.0))
BLOCK_CHECKS = tuple(f"fails_{kind}{amp:g}_k{k:g}" for kind, amp, k in BLOCK_GRID)


def block_checks(profiles, rheobase_pA, *, dt: float = 0.025, settle_ms: float = 500.0,
                 step_ms: float = 600.0) -> list[dict]:
    """Run every ``BLOCK_GRID`` check on every profile (``rheobase_pA``: one per profile) and
    report, per profile, which checks fail and the late firing rate in each."""
    n_c = len(BLOCK_GRID)
    profs = [p for p in profiles for _ in range(n_c)]
    n = len(profs)
    patch = np.tile(np.arange(n_c), len(profiles))
    k_clamp = np.array([k for _, _, k in BLOCK_GRID])
    pop = cm.Population(profs, patch=patch, n_patches=n_c, ecs_volume_pl=np.full(n_c, 1e12),
                        rng=np.random.default_rng(0))
    pop.k_o[:] = k_clamp
    zero = np.zeros(n)
    for _ in range(int(settle_ms / dt)):
        pop.step(dt, zero, zero)
        pop.k_o[:] = k_clamp
    amps = np.ravel([[a if kind == "abs" else a * r for kind, a, _ in BLOCK_GRID] for r in rheobase_pA])
    i_dens = amps * 1e-6 / pop.area
    late = np.zeros(n)
    for k in range(int(step_ms / dt)):
        s = pop.step(dt, i_dens, zero)
        pop.k_o[:] = k_clamp
        if k * dt >= step_ms - 200.0:
            late += s
    rate = late / 0.2
    out = []
    for i in range(len(profiles)):
        r = rate[i * n_c:(i + 1) * n_c]
        out.append({**{name: bool(r[j] < 2.0) for j, name in enumerate(BLOCK_CHECKS)},
                    **{name.replace("fails_", "late_Hz_"): float(r[j]) for j, name in enumerate(BLOCK_CHECKS)}})
    return out


def evaluate_no_block(families, xs, rheobase_pA) -> list[dict]:
    """``evaluate`` plus the block checks; ``rheobase_pA`` maps family -> target rheobase."""
    feats = evaluate(families, xs)
    checks = block_checks([make_profile(f, x) for f, x in zip(families, xs)], [rheobase_pA[f] for f in families])
    return [{**f, **c} for f, c in zip(feats, checks)]


def rheobase_targets(fit_tgt) -> dict:
    """Each family's target rheobase (pA), the unit of the relative block checks."""
    t = fit_tgt[fit_tgt.feature == "rheobase_pA"].set_index("family")["median"]
    return {f: float(v) for f, v in t.items()}


# ---------------------------------------------------------------------------
# Stage 1: the same fit on four-compartment cells (soma, AIS, two dendrites)
# ---------------------------------------------------------------------------

MORPH_FEATURES = ("soma radius", "dendrite total length", '"apical" total length',
                  "dendrite mean neurite radius", "stems", "dendrite max path distance to soma",
                  "mean initial segment radius")
MC_EXTRA = ("kin", "vt", "vt_k", "coupling", "ais_nav")
MC_X_LOW = np.r_[[-4.0] * len(FIT_PARTS), -1.5, -15.0, -15.0, -3.0, -3.0]
MC_X_HIGH = -MC_X_LOW
MC_EXTRA_SCALE = np.r_[1.0, 8.0, 8.0, 1.5, 1.5]   # log2, mV, mV, log2, log2


def morphology_targets(paths: AtlasPaths, families=tuple(FAMILY_BASE)) -> dict:
    """Median Scala morphology features per family (traced cells only), as plain dicts."""
    pd = _pd()
    m = pd.read_csv(paths.data / "m1_patchseq_morph_features.csv").rename(columns={"cell id": "Cell"})
    meta = pd.read_csv(paths.data / "m1_patchseq_meta_data.csv", sep="\t")
    m = m.merge(meta[["Cell", "RNA family"]], on="Cell")
    med = m.groupby("RNA family")[list(MORPH_FEATURES)].median()
    n = m.groupby("RNA family").size()
    return {f: {**{k: float(med.loc[f, k]) for k in MORPH_FEATURES}, "n_traced": int(n.loc[f])} for f in families}


def make_cell(family: str, x, morph_features: dict):
    """(profile, morphology, AIS Nav factor) of a four-compartment candidate. The channel levels
    follow ``make_profile``; the extras are kinetics (log2), V_T and Kdr offset (mV), dendritic
    coupling (log2 factor on the geometric value) and AIS Nav density (log2 factor on 10x soma)."""
    from . import compartments as cp
    b = base_profile(family)
    n = len(FIT_PARTS)
    expr = dict(b.expr)
    for i, p in enumerate(FIT_PARTS):
        start = b.expr.get(p, 0.0)
        expr[p] = (start if start > 0 else ABSENT_START) * 2.0 ** float(x[i])
    vt = b.vt + float(x[n + 1])
    prof = replace(b, name=family, expr=expr, kin=b.kin * 2.0 ** float(x[n]), vt=vt, vt_k=vt + float(x[n + 2]))
    morph = cp.morphology_from_features(morph_features[family], pyramidal=FAMILY_BASE[family] == "E",
                                        coupling=2.0 ** float(x[n + 3]))
    return prof, morph, 2.0 ** float(x[n + 4])


def evaluate_compartments(families, xs, morph_features) -> list[dict]:
    from . import compartments as cp
    cells = [make_cell(f, x, morph_features) for f, x in zip(families, xs)]
    return [to_scala(f) for f in cp.ephys_batch(cells, step_ms=STEP_MS, settle_ms=SETTLE_MS)]


@dataclass(frozen=True)
class FitSpec:
    extras: tuple
    x_low: np.ndarray
    x_high: np.ndarray
    extra_scale: np.ndarray
    s0: np.ndarray          # starting step of the extras
    s_lo: np.ndarray
    s_hi: np.ndarray
    evaluate: object        # module-level function (families, xs, ctx) -> features


SINGLE = FitSpec(FIT_EXTRA, X_LOW, X_HIGH, EXTRA_SCALE, np.r_[0.4, 0.4, 4.0, 4.0],
                 np.r_[0.05, 0.05, 0.5, 0.5], np.r_[0.8, 0.8, 6.0, 6.0], evaluate)
SINGLE_NO_BLOCK = FitSpec(FIT_EXTRA, X_LOW, X_HIGH, EXTRA_SCALE, np.r_[0.4, 0.4, 4.0, 4.0],
                          np.r_[0.05, 0.05, 0.5, 0.5], np.r_[0.8, 0.8, 6.0, 6.0], evaluate_no_block)
COMPARTMENTS = FitSpec(MC_EXTRA, MC_X_LOW, MC_X_HIGH, MC_EXTRA_SCALE, np.r_[0.4, 4.0, 4.0, 0.5, 0.5],
                       np.r_[0.05, 0.5, 0.5, 0.05, 0.05], np.r_[0.8, 6.0, 6.0, 1.0, 1.0], evaluate_compartments)


def _evaluate_chunk(args):
    fn, families, xs, ctx = args
    return fn(families, xs, ctx)


def evaluate_parallel(families, xs, processes: int = 1, fn=evaluate, ctx=None) -> list[dict]:
    """``fn`` (``evaluate`` or ``evaluate_compartments``) split over worker processes."""
    if processes <= 1:
        return fn(families, xs, ctx)
    import multiprocessing as mp
    idx = [list(range(k, len(families), processes)) for k in range(processes)]
    idx = [ii for ii in idx if ii]
    jobs = [(fn, [families[i] for i in ii], [xs[i] for i in ii], ctx) for ii in idx]
    with mp.get_context("fork").Pool(len(jobs)) as pool:
        res = pool.map(_evaluate_chunk, jobs)
    out = [None] * len(families)
    for ii, r in zip(idx, res):
        for i, f in zip(ii, r):
            out[i] = f
    return out


def fit_families(fit_tgt, allen, families=tuple(FAMILY_BASE), generations: int = 20, lam: int = 12,
                 mu: int = 4, seed: int = 2026, processes: int = 1, prior_weight: float = 0.5,
                 log=print, spec: FitSpec = SINGLE, ctx=None) -> dict:
    """Stage 2: a small evolution strategy per family, all families' candidates simulated together.

    Each generation draws ``lam`` candidates around each family's mean (the mean itself is kept
    as one candidate after the first generation), recombines the best ``mu`` with log weights,
    and adapts a per-parameter step from their spread. Returns, per family, the best
    (loss, x, features, z-scores) found and the loss history.

    ``spec`` picks the model: ``SINGLE`` (stage 2, one compartment) or ``COMPARTMENTS``
    (stage 1, with ``ctx`` the per-family morphology from ``morphology_targets``)."""
    n = len(FIT_PARTS)
    scales = {f: target_scales(fit_tgt, f) for f in families}
    prior = {f: gene_prior(allen, f) for f in families}
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    k = len(spec.extras)
    s_lo = np.r_[[0.05] * n, spec.s_lo]
    s_hi = np.r_[[1.5] * n, spec.s_hi]
    state = {f: {"m": np.r_[prior[f], np.zeros(k)], "s": np.r_[[0.6] * n, spec.s0],
                 "best": (np.inf, None, None, None), "history": []} for f in families}
    rng = np.random.default_rng(seed)
    for g in range(generations):
        fams, xs = [], []
        for f in families:
            st = state[f]
            for j in range(lam):
                x = st["m"].copy() if (j == 0 and g > 0) else np.clip(st["m"] + st["s"] * rng.standard_normal(n + k), spec.x_low, spec.x_high)
                fams.append(f)
                xs.append(x)
        feats = evaluate_parallel(fams, xs, processes, spec.evaluate, ctx)
        for f in families:
            st = state[f]
            cand = sorted(((fit_loss(o, scales[f], x, prior[f], prior_weight, spec.extra_scale), i) for i, (ff, x, o) in
                           enumerate(zip(fams, xs, feats)) if ff == f), key=lambda c: c[0])
            if cand[0][0] < st["best"][0]:
                i = cand[0][1]
                st["best"] = (cand[0][0], xs[i], feats[i], z_scores(feats[i], scales[f]))
            top = np.array([xs[i] for _, i in cand[:mu]])
            sd = np.sqrt(w @ ((top - st["m"]) ** 2))
            st["s"] = np.clip(0.6 * st["s"] + 0.4 * 1.3 * sd, s_lo, s_hi)
            st["m"] = w @ top
            st["history"].append(cand[0][0])
        if log:
            log(f"gen {g:2d}  " + "  ".join(f"{f} {state[f]['best'][0]:.1f}" for f in families))
    return state

"""Two model organisms on one cell model: neurons and non-neurons in one tissue.

Tissue: a 4 x 2 sheet of patches (columns wrap into a ring). Each patch holds 16 glutamatergic
and 8 GABAergic base neurons, three astrocytes and one progenitor (OPC-like), all built from
``cell_model`` profiles, sharing that patch's extracellular K+, glutamate and lactate. Astrocytes
form a Cx43 syncytium within and between patches; progenitors receive AMPA synapses from local
excitatory neurons.

Experiments
1. Cell identity: the step-current protocol on each base type against literature targets.
2. Hebbian assemblies: four items (one per column) are stimulated in turn while E->E synapses
   learn by STDP with synaptic scaling. Assembly strength = within-item / between-item weight.
3. Working memory with Miller-style beta control: cue an item, present a distractor from
   another column mid-delay, then a non-specific probe; decode the cued item from the probe
   response. Arms: no beta; global beta (beta high everywhere through the delay, Lundqvist 2016
   style); spatial beta (Lundqvist 2023 "spatial computing": beta released over the target
   column during encoding, then held high over all columns through the delay to protect synaptic
   resources and gate distractors). The probe always has beta off everywhere, so the
   readout never uses the controller's knowledge. Glial arms rerun spatial beta with astrocyte
   Kir4.1 knocked out, or Cx43 knocked out.
4. Latent-space probe: the same measurements (participation ratio, TWO-NN dimension, item
   decoding, cross-organism RSA) applied to (a) neural population activity, (b) synaptic
   state (each excitatory cell's short-term release efficacy u*x), (c) the glial/extracellular
   state and (d) cell-type space.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import cell_model as cm
from . import latent_probe as lp

COLS, ROWS = 4, 2
N_E, N_I, N_A = 16, 8, 3   # per patch: excitatory, inhibitory neurons, astrocytes (one progenitor)
DT = 0.05                     # ms
BIN = 25.0                    # ms, recording bin
CALIBRATION_SEEDS = [0, 1, 2, 3]
EVAL_SEEDS = [30000 + i for i in range(6)]

# synaptic weights: conductance density increment per presynaptic spike (mS/cm2)
W_EE, W_EE_FAR, W_EI, W_IE, W_II, W_EP = 0.0203, 0.00386, 0.025, 0.035, 0.006, 0.01
W_MAX = 0.035
A_PLUS, A_MINUS = 0.06, 0.025      # triplet STDP (relative to W_MAX); LTD/LTP crossover near 8-10 Hz
TARGET_HZ, SCALE_RATE = 2.5, 0.0   # 0: fixed synaptic budget per cell (pure heterosynaptic competition)
P_EE, P_EE_FAR, P_EI, P_IE, P_II, P_EP = 0.4, 0.08, 0.7, 0.8, 0.4, 0.5

I_BG, I_NOISE, I_CUE, I_PROBE = 0.189, 0.9, 2.11, 0.78   # uA/cm2 (working-memory regime found on calibration seeds 0-3)
T_REST = 750.0                                       # ms of rest between training items
I_TRAIN = 1.5                                        # uA/cm2, item drive while assemblies learn
BETA_AMP, BETA_HZ, BETA_BURST_RATE, BETA_CYCLES = 9.0, 20.0, 30.0, 3

T_CUE = (200.0, 450.0)
T_DISTRACT = (750.0, 900.0)
T_PROBE = (1350.0, 1500.0)
T_END = 1550.0

# Which neurons the tissue is built from. "base" is the original neuron_E / neuron_I pair; "atlas"
# uses the atlas-matched IT, PV and SST cells (PV and SST alternate within each patch's
# interneurons). ``configure`` switches the set and applies that set's tuned parameters.
E_PROFILE = cm.NEURON_E
I_PROFILES = (cm.NEURON_I,)
TUNABLE = ("W_EE", "W_EE_FAR", "W_EI", "W_IE", "I_BG", "I_CUE", "I_PROBE", "I_TRAIN", "BETA_AMP")
BASE_PARAMS = {k: globals()[k] for k in TUNABLE}
# atlas-cell working-memory regime, found on calibration seeds 0-3 (tools/atlas_wm_search.py: 60-config
# screen on seeds 0-1, trained runs of the top 8 on seeds 0-3, then a local refine on seeds 0-1;
# picked as the config that both learns assemblies and keeps memory). W_EE_FAR = 0.19 x W_EE. Beta
# stays at the base tissue's BETA_AMP: the search scored no-beta trials only, and its own beta value
# (15.4) broke spatial beta on calibration (19% correct), while 9 gave 94% global / 88% spatial.
ATLAS_PARAMS: dict = {
    "W_EE": 0.025795766567798938, "W_EE_FAR": 0.19 * 0.025795766567798938,
    "W_EI": 0.024383393897964893, "W_IE": 0.045105674814179944,
    "I_BG": 0.22977224021522866, "I_CUE": 5.106295909953643, "I_PROBE": 2.171774069734735,
    "I_TRAIN": 2.5740075850603983,
}
CELL_SET = "base"


def configure(cells: str = "base", **overrides) -> None:
    """Build the tissue from ``cells`` ("base" or "atlas") with that set's parameters, plus any
    ``overrides`` (names from ``TUNABLE``). Call it in every worker process."""
    global E_PROFILE, I_PROFILES, CELL_SET
    g = globals()
    if cells == "base":
        E_PROFILE, I_PROFILES, params = cm.NEURON_E, (cm.NEURON_I,), dict(BASE_PARAMS)
    elif cells == "atlas":
        from . import atlas_cells as ac
        E_PROFILE, I_PROFILES = ac.IT, (ac.PV, ac.SST)
        params = {**BASE_PARAMS, **ATLAS_PARAMS}
    else:
        raise ValueError(cells)
    bad = set(overrides) - set(TUNABLE)
    if bad:
        raise ValueError(f"not tunable: {sorted(bad)}")
    params.update(overrides)
    for k, v in params.items():
        g[k] = v
    CELL_SET = cells


ARMS = ("no_beta", "global_beta", "spatial_beta", "spatial_beta_kir41_ko", "spatial_beta_cx43_ko",
        "spatial_beta_ko_clamp", "spatial_beta_astro_ca_clamp")


# ---------------------------------------------------------------------------
# Tissue
# ---------------------------------------------------------------------------

def build_tissue(seed: int, *, astro_profile: cm.Profile = cm.ASTROCYTE) -> cm.Population:
    rng = np.random.default_rng(seed)
    n_patch = COLS * ROWS
    i_profs = [I_PROFILES[k % len(I_PROFILES)] for k in range(N_I)]
    profiles, patch = [], []
    for p in range(n_patch):
        profiles += [E_PROFILE] * N_E + i_profs + [astro_profile] * N_A + [cm.PROGENITOR]
        patch += [p] * (N_E + N_I + N_A + 1)
    patch = np.array(patch)
    # columns wrap into a ring, so no column sits at an edge with fewer neighbours
    edges = [(r * COLS + c, r * COLS + (c + 1) % COLS) for r in range(ROWS) for c in range(COLS)]
    edges += [(c, COLS + c) for c in range(COLS)]
    pop = cm.Population(profiles, patch=patch, n_patches=n_patch,
                        ecs_volume_pl=np.full(n_patch, 2.2 * (N_E + N_I)),
                        patch_edges=np.array(edges), rng=rng, jitter=0.08)
    n = pop.n
    col = patch % COLS
    pr, pc = patch // COLS, col
    same = patch[:, None] == patch[None, :]
    dcol = np.abs(pc[:, None] - pc[None, :])
    dcol = np.minimum(dcol, COLS - dcol)
    near = (np.abs(pr[:, None] - pr[None, :]) + dcol) == 1
    e, i = pop.is_exc, pop.is_inh
    u = rng.random((n, n))
    no_self = ~np.eye(n, dtype=bool)

    def draw(post, pre, p_same, p_near, w_same, w_near):
        m = (post[:, None] & pre[None, :] & no_self)
        c_same = m & same & (u < p_same)
        c_near = m & near & (u < p_near)
        w = np.where(c_same, w_same, 0.0) + np.where(c_near, w_near, 0.0)
        return w * rng.uniform(0.6, 1.4, (n, n)), c_same | c_near

    w_ee, c_ee = draw(e, e, P_EE, P_EE_FAR, W_EE, W_EE_FAR)
    w_ei, c_ei = draw(i, e, P_EI, 0.2, W_EI, 0.5 * W_EI)
    w_ep, c_ep = draw(pop.is_prog, e, P_EP, 0.0, W_EP, 0.0)
    w_ie, c_ie = draw(e, i, P_IE, 0.0, W_IE, 0.0)
    w_ii, c_ii = draw(i, i, P_II, 0.0, W_II, 0.0)
    w_ip, c_ip = draw(pop.is_prog, i, 0.3, 0.0, 0.5 * W_IE, 0.0)
    # equalise each excitatory cell's total E->E and I->E input at birth, so the random wiring of a
    # small network doesn't make one column more excitable than another before learning starts
    ex = np.flatnonzero(e)
    for w in (w_ee, w_ie):
        tot = w[ex].sum(axis=1, keepdims=True)
        w[ex] = np.where(tot > 0, w[ex] * tot.mean() / np.maximum(tot, 1e-12), 0.0)
    pop.w_ampa = w_ee + w_ei + w_ep
    pop.w_gaba = w_ie + w_ii + w_ip
    pop.conn = c_ee | c_ei | c_ep | c_ie | c_ii | c_ip
    pop.plastic = c_ee
    # each cell's synaptic budget: the summed strength of its plastic E inputs at birth
    pop.budget = np.where(pop.plastic, pop.w_ampa, 0.0)[pop.is_exc].sum(axis=1)
    # gap junctions: astrocytes form a Cx43 syncytium, all-to-all within a patch and one-to-one with
    # each neighbouring patch; interneurons couple within a patch (Cx36)
    by_patch = [np.flatnonzero(pop.is_astro & (patch == p)) for p in range(n_patch)]
    pairs = [(a, b) for g in by_patch for k, a in enumerate(g) for b in g[k + 1:]]
    pairs += [(a, b) for pa, pb in edges for a, b in zip(by_patch[pa], by_patch[pb])]
    pop.add_gap_junctions(np.array(pairs), "cx43")
    ii = np.flatnonzero(i)
    ip = np.array([(a, b) for a in ii for b in ii if a < b and patch[a] == patch[b]])
    pop.add_gap_junctions(ip, "cx36")
    pop.column = col
    return pop


def knockout(pop: cm.Population, part: str, cells: np.ndarray) -> None:
    k = cm.PART_NAMES.index(part)
    pop.expr[cells, k] = 0.0
    pop.g[part] = pop.expr[:, k] * cm.PARTS[part][1]
    pop.lvl[part] = pop.expr[:, k]
    if part in ("cx43", "cx36"):
        pop.gj_mask(cells, 0.0)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

class Runner:
    def __init__(self, pop: cm.Population, seed: int):
        self.pop = pop
        self.rng = np.random.default_rng(seed + 991)
        self.noise = np.zeros(pop.n)
        self.beta_phase_end = np.zeros(pop.n_patches)   # ms when the current burst ends (per patch)
        self.beta_start = np.zeros(pop.n_patches)

    def beta_drive(self, beta_on: np.ndarray) -> np.ndarray:
        """Brief 20 Hz beta bursts (3 cycles) onto each patch's interneurons, started at random
        while beta is on for that patch."""
        pop, t = self.pop, self.pop.t
        start = beta_on & (t >= self.beta_phase_end) & (self.rng.random(pop.n_patches) < BETA_BURST_RATE * DT * 1e-3)
        dur = BETA_CYCLES * 1000.0 / BETA_HZ
        self.beta_start = np.where(start, t, self.beta_start)
        self.beta_phase_end = np.where(start, t + dur, self.beta_phase_end)
        active = beta_on & (t < self.beta_phase_end)
        ph = 2 * np.pi * BETA_HZ * 1e-3 * (t - self.beta_start)
        env = np.where(active, 0.5 * (1 - np.cos(ph)), 0.0)
        return np.where(pop.is_inh, BETA_AMP * env[pop.patch], 0.0)

    def run(self, duration: float, stim: callable, beta_on: callable, *, learn: bool = False,
            scale: bool | None = None, record: bool = True, scale_every: float = 100.0,
            post_step: callable | None = None, on_spikes: callable | None = None) -> dict:
        """Advance the tissue. ``learn`` gates STDP (a third factor: plasticity is on only while a
        stimulus is attended); ``scale`` runs homeostatic synaptic scaling (defaults to ``learn``).
        ``on_spikes``, if given, is called with each step's spike vector (after ``post_step``)."""
        scale = learn if scale is None else scale
        pop = self.pop
        steps = int(round(duration / DT))
        per_bin = int(round(BIN / DT))
        e_idx = np.flatnonzero(pop.is_exc)
        rates, glia, lfp, syn = [], [], [], []
        counts = np.zeros(len(e_idx))
        col_spk = np.zeros(COLS)
        astro = np.flatnonzero(pop.is_astro)
        tau_n = 5.0
        a = np.exp(-DT / tau_n)
        sig = I_NOISE * np.sqrt(1 - a * a)
        next_scale = pop.t + scale_every
        for k in range(steps):
            t = pop.t
            self.noise = a * self.noise + sig * self.rng.normal(0.0, 1.0, pop.n)
            i_ext = np.where(pop.is_neuron, I_BG + self.noise, 0.0) + stim(t)
            b = self.beta_drive(beta_on(t))
            s = pop.step(DT, i_ext, b, learn=learn, w_max=W_MAX, a_plus=A_PLUS, a_minus=A_MINUS)
            if post_step is not None:
                post_step(pop, t)
            if on_spikes is not None:
                on_spikes(s)
            if record:
                counts += s[e_idx]
                col_spk += np.bincount(pop.column[s & pop.is_exc], minlength=COLS)
                if (k + 1) % int(round(1.0 / DT)) == 0:
                    lfp.append(col_spk.copy())
                    col_spk[:] = 0
                if (k + 1) % per_bin == 0:
                    rates.append(counts * 1000.0 / BIN)
                    counts = np.zeros(len(e_idx))
                    per_patch = lambda x: x[astro].reshape(pop.n_patches, N_A).mean(axis=1)  # noqa: E731
                    glia.append(np.concatenate([per_patch(pop.v), pop.k_o, per_patch(pop.astro_ca), pop.glu_o,
                                                pop.lac_o, per_patch(pop.atp)]))
                    syn.append(pop.stp_u[e_idx] * pop.stp_x[e_idx])   # release efficacy of each E cell's synapses
            if scale and pop.t >= next_scale:
                pop.synaptic_scaling(target_hz=TARGET_HZ, rate=SCALE_RATE)
                next_scale += scale_every
        return {"rates": np.array(rates), "glia": np.array(glia), "lfp": np.array(lfp), "syn": np.array(syn)}


def column_cells(pop: cm.Population, c: int) -> np.ndarray:
    return pop.is_exc & (pop.column == c)


def stim_item(pop: cm.Population, c: int, amp: float) -> np.ndarray:
    return np.where(column_cells(pop, c), amp, 0.0)


def assembly_strength(pop: cm.Population) -> float:
    e = pop.is_exc
    same = (pop.column[:, None] == pop.column[None, :])
    w = pop.w_ampa
    m = pop.plastic
    within = w[m & same].mean()
    between = w[m & ~same].mean() if (m & ~same).any() else np.nan
    del e
    return float(within / between)


def train(seed: int, reps: int = 6) -> tuple[cm.Population, dict]:
    pop = build_tissue(seed)
    r = Runner(pop, seed)
    off = lambda t: np.zeros(pop.n_patches, dtype=bool)  # noqa: E731
    r.run(500.0, lambda t: 0.0, off, record=False)
    before = assembly_strength(pop)
    order_rng = np.random.default_rng(seed + 5)
    for _ in range(reps):
        for c in order_rng.permutation(COLS):
            st = stim_item(pop, int(c), I_TRAIN)
            r.run(T_CUE[1] - T_CUE[0], lambda t, st=st: st, off, learn=True, scale=False, record=False)
            r.run(T_REST, lambda t: 0.0, off, learn=False, scale=True, record=False)
    r.run(300.0, lambda t: 0.0, off, record=False)
    return pop, {"assembly_before": before, "assembly_after": assembly_strength(pop),
                 "mean_rate_e": float(pop.rate_est[pop.is_exc].mean())}


def beta_schedule(arm: str, cue: int, pop: cm.Population):
    cued_patch = (np.arange(pop.n_patches) % COLS) == cue
    allp = np.ones(pop.n_patches, dtype=bool)
    none = np.zeros(pop.n_patches, dtype=bool)
    if arm == "no_beta":
        return lambda t: none
    if arm == "global_beta":
        return lambda t: allp if T_CUE[1] <= t - pop.t0 < T_PROBE[0] else none
    # spatial (Lundqvist 2023): beta released over the target column during encoding,
    # then held high over all columns through the delay to protect synaptic resources and
    # gate distractors; off everywhere at probe so readout never uses controller knowledge
    def _spatial(t):
        x = t - pop.t0
        if T_CUE[0] <= x < T_CUE[1]:
            return ~cued_patch
        if T_CUE[1] <= x < T_PROBE[0]:
            return allp
        return none
    return _spatial


def wm_trial(trained: cm.Population, seed: int, arm: str, cue: int, distractor: int, trial_seed: int) -> dict:
    pop = copy.deepcopy(trained)
    if arm.endswith("kir41_ko"):
        knockout(pop, "kir41", pop.is_astro)
    if arm.endswith("cx43_ko"):
        knockout(pop, "cx43", pop.is_astro)
    pop.t0 = pop.t
    r = Runner(pop, trial_seed)
    s_cue = stim_item(pop, cue, I_CUE)
    s_dis = stim_item(pop, distractor, I_CUE)
    s_probe = np.where(pop.is_exc, I_PROBE, 0.0)

    def stim(t):
        x = t - pop.t0
        if T_CUE[0] <= x < T_CUE[1]:
            return s_cue
        if T_DISTRACT[0] <= x < T_DISTRACT[1]:
            return s_dis
        if T_PROBE[0] <= x < T_PROBE[1]:
            return s_probe
        return 0.0

    post_step = None
    if arm.endswith("ko_clamp"):
        def post_step(p, t):
            if t - p.t0 >= T_CUE[1]:
                p.k_o[:] = p.k_o.mean()
    elif arm.endswith("astro_ca_clamp"):
        def post_step(p, t):
            if t - p.t0 >= T_CUE[1]:
                p.astro_ca[p.is_astro] = p.astro_ca[p.is_astro].mean()

    rec = r.run(T_END, stim, beta_schedule(arm, cue, pop), post_step=post_step)
    e_col = pop.column[pop.is_exc]
    b0, b1 = int(T_PROBE[0] / BIN), int((T_PROBE[1] + 50) / BIN)
    probe_rates = np.array([rec["rates"][b0:b1, e_col == c].mean() for c in range(COLS)])
    d0, d1 = int((T_DISTRACT[0]) / BIN), int((T_DISTRACT[1]) / BIN)
    dis_rate = float(rec["rates"][d0:d1, e_col == distractor].mean())
    decoded = int(np.argmax(probe_rates))
    others = [c for c in range(COLS) if c != cue]
    neutral_cols = [c for c in others if c != distractor]
    neutral_rate = float(np.mean([probe_rates[c] for c in neutral_cols]))
    wt_mem_hz = float(probe_rates[cue] - neutral_rate)
    wt_sel = float(wt_mem_hz / max(probe_rates[cue] + neutral_rate, 1e-9))
    tot = probe_rates.sum()
    # gamma: relative 30-80 Hz power in delay (summed LFP) and active cue/probe (cued column)
    def _gamma_spec(sig):
        x = sig - sig.mean()
        if x.std() < 1e-12:
            return 0.0, float("nan")
        f = np.fft.rfftfreq(len(x), 1e-3)
        psd = np.abs(np.fft.rfft(x)) ** 2
        frac = float(psd[(f >= 30) & (f <= 80)].sum() / max(psd[(f >= 4) & (f <= 200)].sum(), 1e-12))
        band = (f >= 20) & (f <= 120)
        pk = float(f[band][np.argmax(psd[band])]) if band.any() else float("nan")
        return frac, pk

    gamma, _ = _gamma_spec(rec["lfp"][int(T_CUE[1]):int(T_PROBE[0])].sum(axis=1))
    cue_gamma, cue_peak = _gamma_spec(rec["lfp"][int(T_CUE[0]):int(T_CUE[1]), cue])
    probe_gamma, _ = _gamma_spec(rec["lfp"][int(T_PROBE[0]):int(T_PROBE[1]), cue])
    return {"seed": seed, "arm": arm, "cue": cue, "distractor": distractor, "decoded": decoded,
            "correct": decoded == cue, "probe_rates": probe_rates.tolist(),
            "memory_index": float((probe_rates[cue] - probe_rates[others].mean()) / max(tot, 1e-9)),
            "neutral_probe_Hz": neutral_rate, "within_trial_memory_Hz": wt_mem_hz,
            "within_trial_selectivity": wt_sel,
            "distractor_index": float((probe_rates[distractor] - np.mean([probe_rates[c] for c in others if c != distractor]))
                                      / max(tot, 1e-9)),
            "distractor_evoked_Hz": dis_rate, "delay_gamma_fraction": gamma,
            "cue_gamma_fraction": cue_gamma, "cue_gamma_peak_Hz": cue_peak,
            "probe_gamma_fraction": probe_gamma,
            "mean_k_o": float(rec["glia"][:, COLS * ROWS:2 * COLS * ROWS].mean()),
            "max_k_o": float(rec["glia"][:, COLS * ROWS:2 * COLS * ROWS].max()),
            "astro_v": float(rec["glia"][:, :COLS * ROWS].mean()),
            "rates": rec["rates"].astype(np.float32), "glia": rec["glia"].astype(np.float32),
            "syn": rec["syn"].astype(np.float32)}


def run_seed(seed: int, trials_per_cue: int = 2) -> dict:
    t0 = time.perf_counter()
    trained, tr = train(seed)
    rows = []
    rng = np.random.default_rng(seed + 77)
    for cue in range(COLS):
        for k in range(trials_per_cue):
            dis = int(rng.choice([c for c in range(COLS) if c != cue]))
            for arm in ARMS:
                rows.append(wm_trial(trained, seed, arm, cue, dis, trial_seed=seed * 100 + cue * 10 + k))
    # progenitor activity signal accumulated during training (activity-dependent cue for later fate)
    prog = trained.diff_signal[trained.is_prog]
    return {"seed": seed, "train": tr, "trials": rows, "progenitor_signal": prog.tolist(),
            "elapsed_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Cell identity and cell-type space
# ---------------------------------------------------------------------------

CELL_TYPES = cm.CELL_TYPES
FEATURES = ("rest_mV", "input_resistance_MOhm", "tau_ms", "sag_ratio", "rheobase_pA", "max_rate_Hz",
            "fi_slope_Hz_per_pA", "ap_threshold_mV", "ap_peak_mV", "ap_halfwidth_ms", "ahp_mV",
            "adaptation_index", "rectification")


def cell_identity() -> dict:
    feats = cm.ephys_batch([(p, None) for p in CELL_TYPES.values()])
    return {name: {"features": f, "score": cm.score_features(f, cm.TARGETS[name])}
            for name, f in zip(CELL_TYPES, feats)}


def cell_type_space(seed: int, per_type: int = 10, jitter: float = 0.25) -> dict:
    rng = np.random.default_rng(seed)
    cells, labels = [], []
    for name, prof in CELL_TYPES.items():
        for _ in range(per_type):
            cells.append((prof, rng.lognormal(0.0, jitter, len(cm.PART_NAMES))))
            labels.append(name)
    feats = cm.ephys_batch(cells, settle_ms=800.0, step_ms=600.0)
    expr = np.array([p.vector() * f for p, f in cells])
    ep = np.array([[f[k] if np.isfinite(f[k]) else 0.0 for k in FEATURES] for f in feats])
    spk = np.array([[1.0 if f["spiking"] else 0.0] for f in feats])
    x = np.hstack([np.log(expr + 0.01), ep, spk])
    return {"seed": seed, "x": x.tolist(), "labels": labels, "features": feats}


# ---------------------------------------------------------------------------
# Latent-space probe across the three levels
# ---------------------------------------------------------------------------

PHASES = {"cue": (T_CUE[0], T_CUE[1]), "early_delay": (T_CUE[1], T_DISTRACT[0]),
          "late_delay": (T_DISTRACT[1] + 100, T_PROBE[0]), "probe": (T_PROBE[0], T_PROBE[1] + 50)}


def latent_analysis(seed_results: list[dict], type_spaces: list[dict], arm: str = "spatial_beta") -> dict:
    out = {}
    for level, key in (("neural", "rates"), ("synaptic", "syn"), ("glial", "glia")):
        xs, labels, groups, per_seed = [], [], [], []
        for sr in seed_results:
            trials = [t for t in sr["trials"] if t["arm"] == arm]
            means = []
            for cue in range(COLS):
                for ph, (a, b) in PHASES.items():
                    rows = []
                    for t in trials:
                        if t["cue"] != cue:
                            continue
                        m = np.asarray(t[key])
                        seg = m[int(a / BIN):int(b / BIN)]
                        rows.append(seg.mean(axis=0))
                        if ph == "late_delay":
                            xs.append(seg.mean(axis=0))
                            labels.append(cue)
                            groups.append(sr["seed"])
                    means.append(np.mean(rows, axis=0))
            per_seed.append(np.array(means))
        # within-seed samples for dimension/decoding (features differ by seed for neurons, so
        # dimension and decoding are computed per seed and averaged; RSA compares seeds)
        dims, decs = [], []
        for sr in seed_results:
            trials = [t for t in sr["trials"] if t["arm"] == arm]
            samples, labs, grp = [], [], []
            for j, t in enumerate(trials):
                m = np.asarray(t[key])
                a, b = PHASES["late_delay"]
                for row in m[int(a / BIN):int(b / BIN)]:
                    samples.append(row)
                    labs.append(t["cue"])
                    grp.append(j)
            pr = lp.probe(np.array(samples), np.array(labs), np.array(grp))
            dims.append(pr)
            decs.append(pr["decode"]["accuracy"])
        out[level] = {"participation_ratio": float(np.mean([d["participation_ratio"] for d in dims])),
                      "pr_fraction": float(np.mean([d["pr_fraction"] for d in dims])),
                      "dim90": float(np.mean([d["dim90"] for d in dims])),
                      "twonn": float(np.nanmean([d["twonn"] for d in dims])),
                      "features": dims[0]["features"],
                      "late_delay_item_decoding": float(np.mean(decs)), "chance": 1.0 / COLS,
                      # train on five organisms, test on the sixth: only meaningful where features line
                      # up across organisms (patch-level glial state), not for per-neuron features
                      "cross_organism_decoding": (lp.decode(lp.standardize(np.array(xs)), np.array(labels),
                                                            np.array(groups))["accuracy"]
                                                  if level == "glial" else float("nan")),
                      "rsa_stability": lp.rsa_stability(per_seed)}
    xs = np.vstack([np.array(ts["x"]) for ts in type_spaces])
    labs = np.concatenate([ts["labels"] for ts in type_spaces])
    grp = np.concatenate([[ts["seed"]] * len(ts["labels"]) for ts in type_spaces])
    pr = lp.probe(xs, labs, grp)
    neuron = np.array([lab.startswith("neuron") for lab in labs])
    per_seed = []
    for ts in type_spaces:
        x = np.array(ts["x"])
        lab = np.array(ts["labels"])
        per_seed.append(np.array([x[lab == name].mean(axis=0) for name in CELL_TYPES]))
    out["cell_type"] = {"participation_ratio": pr["participation_ratio"], "pr_fraction": pr["pr_fraction"],
                        "dim90": pr["dim90"], "twonn": pr["twonn"], "features": pr["features"],
                        "type_decoding": pr["decode"]["accuracy"], "chance": pr["decode"]["chance"],
                        "neuron_vs_non_neuron_decoding": lp.decode(lp.standardize(xs), neuron, grp)["accuracy"],
                        "rsa_stability": lp.rsa_stability(per_seed)}
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _ci(v: list[float], seed: int = 0) -> list[float]:
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def summarize(seed_results: list[dict]) -> dict:
    out = {"train": {k: float(np.mean([s["train"][k] for s in seed_results])) for k in seed_results[0]["train"]}}
    arms = {}
    for arm in ARMS:
        per_seed = {k: [] for k in ("correct", "memory_index", "neutral_probe_Hz",
                                     "within_trial_memory_Hz", "within_trial_selectivity",
                                     "distractor_index", "distractor_evoked_Hz",
                                     "delay_gamma_fraction", "cue_gamma_fraction", "cue_gamma_peak_Hz",
                                     "probe_gamma_fraction", "mean_k_o", "max_k_o", "astro_v")}
        for s in seed_results:
            tr = [t for t in s["trials"] if t["arm"] == arm]
            for k in per_seed:
                per_seed[k].append(float(np.mean([t[k] for t in tr])))
        arms[arm] = {k: {"mean": float(np.mean(v)), "ci95": _ci(v)} for k, v in per_seed.items()}
    out["arms"] = arms
    paired = {}
    for a, b in (("spatial_beta", "no_beta"), ("spatial_beta", "global_beta"), ("global_beta", "no_beta"),
                 ("spatial_beta_kir41_ko", "spatial_beta"), ("spatial_beta_cx43_ko", "spatial_beta"),
                 ("spatial_beta_ko_clamp", "spatial_beta"), ("spatial_beta_astro_ca_clamp", "spatial_beta")):
        if a not in ARMS or b not in ARMS:
            continue
        for k in ("correct", "memory_index", "within_trial_memory_Hz", "within_trial_selectivity",
                  "neutral_probe_Hz", "distractor_index", "max_k_o"):
            d = []
            for s in seed_results:
                ta = [t[k] for t in s["trials"] if t["arm"] == a]
                tb = [t[k] for t in s["trials"] if t["arm"] == b]
                d.append(float(np.mean(ta) - np.mean(tb)))
            paired[f"{a}-{b}:{k}"] = {"mean": float(np.mean(d)), "ci95": _ci(d)}
    out["paired"] = paired
    out["paired_memory"] = paired_memory(seed_results)
    out["progenitor_signal"] = float(np.mean([np.mean(s["progenitor_signal"]) for s in seed_results]))
    return out


def paired_memory(seed_results: list[dict]) -> dict:
    """Probe response of a column when it was cued minus its response when another column was
    cued (Hz). Pairing within a column removes each column's own excitability, which the raw
    argmax readout does not. Also the same quantity for the distractor column."""
    out = {}
    for arm in ARMS:
        cued, dis = [], []
        for s in seed_results:
            tr = [t for t in s["trials"] if t["arm"] == arm]
            pc, pd = [], []
            for c in range(COLS):
                when = [t["probe_rates"][c] for t in tr if t["cue"] == c]
                other = [t["probe_rates"][c] for t in tr if t["cue"] != c]
                pc.append(np.mean(when) - np.mean(other))
                dwhen = [t["probe_rates"][c] for t in tr if t["distractor"] == c]
                dother = [t["probe_rates"][c] for t in tr if t["distractor"] != c and t["cue"] != c]
                if dwhen and dother:
                    pd.append(np.mean(dwhen) - np.mean(dother))
            cued.append(float(np.mean(pc)))
            dis.append(float(np.mean(pd)))
        out[arm] = {"cued_Hz": {"mean": float(np.mean(cued)), "ci95": _ci(cued), "per_seed": cued},
                    "distractor_Hz": {"mean": float(np.mean(dis)), "ci95": _ci(dis)}}
    return out


def _strip(sr: dict) -> dict:
    sr = dict(sr)
    sr["trials"] = [{k: v for k, v in t.items() if k not in ("rates", "glia", "syn")} for t in sr["trials"]]
    return sr


def _worker_init(cells: str, arms: tuple) -> None:
    global ARMS
    configure(cells)
    ARMS = tuple(arms)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="eval")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--trials-per-cue", type=int, default=2)
    ap.add_argument("--out", default="docs/experiments/two-organism-results.json.gz")
    ap.add_argument("--cells", default="base", choices=("base", "atlas"))
    ap.add_argument("--arms", default=None, help="comma-separated subset of ARMS (default: all)")
    a = ap.parse_args()
    configure(a.cells)
    global ARMS
    if a.arms:
        wanted = tuple(a.arms.split(","))
        if set(wanted) - set(ARMS):
            ap.error(f"unknown arms: {sorted(set(wanted) - set(ARMS))}")
        ARMS = wanted
    seeds = EVAL_SEEDS if a.seeds == "eval" else (CALIBRATION_SEEDS if a.seeds == "cal" else [int(x) for x in a.seeds.split(",")])
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers, initializer=_worker_init, initargs=(a.cells, ARMS)) as pool:
        ident = pool.submit(cell_identity)
        spaces = [pool.submit(cell_type_space, s) for s in seeds]
        results = list(pool.map(run_seed, seeds, [a.trials_per_cue] * len(seeds)))
        ident = ident.result()
        spaces = [f.result() for f in spaces]
    out = {"study": "two_organism", "cells": a.cells, "params": {k: globals()[k] for k in TUNABLE}, "seeds": seeds, "elapsed_s": time.perf_counter() - t0,
           "cell_identity": ident, "summary": summarize(results),
           "latent": latent_analysis(results, spaces),
           "per_seed": [_strip(r) for r in results],
           "cell_type_space": [{k: v for k, v in s.items() if k != "x"} for s in spaces]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt") as fh:
        json.dump(out, fh, default=float)
    print(json.dumps({"summary": out["summary"], "latent": out["latent"]}, indent=1, default=float))


if __name__ == "__main__":
    main()

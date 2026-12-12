"""One cell model, many cell types: a shared ion-channel parts list with expression profiles.

Every cell in this module, neuron or not, is the same single-compartment conductance model
with the same list of channel parts (named by the mouse genes that encode them). A cell type
is only an *expression profile*: how much of each part the cell makes, how big it is, and
which transmitter it releases. Differentiation is then movement in one shared space, and the
brain-atlas types (BICCN mouse motor cortex) are points in that same space.

Base cell types built here:
- ``NEURON``     excitable base neuron (Nav + Kdr + some Kv3/M/HCN/Cav-SK), glutamatergic or
                 GABAergic by the transmitter bit (Slc17a7 vs Gad1).
- ``ASTROCYTE``  passive, Kir4.1 + K2P dominated, sits near E_K, Cx43-coupled, takes up
                 glutamate (EAAT2) and K+, glycolytic, exports lactate.
- ``PROGENITOR`` OPC-like precursor: high input resistance, small Nav and Kdr (fails to fire a
                 full spike), Ca2+-permeable AMPA receptors that receive neuronal synapses, no
                 gap junctions. Integrates an activity signal for later differentiation.

Physics (units: mV, ms, mS/cm^2, uA/cm^2, uF/cm^2 = 1, mM, pL):
- Traub-type Nav/Kdr kinetics and the slow M current follow Pospischil et al. 2008. Kdr can
  take its own voltage offset (``vt_k``); by default it shares Nav's ``vt``.
- Kv1 (D-type) follows the Golomb et al. 2007 fast-spiking model: a^3 b, a fast (2 ms) and
  b slowly inactivating (150 ms). BK is a phenomenological Ca2+- and voltage-gated K+ current
  whose half-activation voltage falls as Ca2+ rises, with Ca2+ taken in the Cav nanodomain
  (bulk near-membrane Ca2+ plus a term that follows Cav opening; 1 ms gating).
- Reversal potentials are Nernst, from tracked [K+]i, [Na+]i per cell and [K+]o per patch.
- The Na/K pump is electrogenic (3 Na out, 2 K in, 1 ATP per cycle) and runs on each cell's ATP.
- ATP is made from lactate (oxidative) and glucose (glycolytic) on a seconds timescale.
- Synapses: AMPA, NMDA (Mg block), GABA_A; E->E synapses carry Tsodyks-Markram short-term
  plasticity (Mongillo et al. 2008 synaptic working memory) and pair-based STDP with synaptic
  scaling (Hebbian learning that cannot run away).
- Top-down beta (Miller): brief 20 Hz bursts delivered to interneurons patch by patch, so
  beta can be held high over some places and released over others (Lundqvist et al. 2023,
  "spatial computing"). Gamma is not imposed; it comes out of the E/I loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

RT_F = 26.7          # mV at 37 C
FLUX = 1.036e-5      # mM per (pA * ms) per pL: converts a membrane current into a concentration change
NA_O = 145.0         # mM, extracellular Na+ (held fixed; the extracellular Na+ pool is large)
E_CL = -75.0         # mV
E_CA = 120.0         # mV
MG_O = 1.0           # mM extracellular Mg2+
# E->E short-term plasticity (Tsodyks-Markram, as in Mongillo et al. 2008). A small U keeps
# spontaneous firing (a few Hz) from saturating facilitation, so a cue can leave a trace; release is
# normalised by STP_NORM, the efficacy at that spontaneous rate, so baseline coupling is unchanged.
ENDFOOT_RATE, K_I_REST = 2e-3, 130.0   # 1/ms astrocyte endfoot K+ release to blood; resting [K+]i
STP_U, STP_TAU_F, STP_TAU_D, STP_NORM = 0.0208, 1536.0, 200.0, 0.117
TAU_GABA = 4.5  # ms, fast PV-like GABA_A decay time constant (emergent PING gamma)

# ---------------------------------------------------------------------------
# The shared parts list
# ---------------------------------------------------------------------------

# part: (genes, reference density, unit, what it is)
PARTS: dict[str, tuple[str, float, str, str]] = {
    "nav":    ("Scn1a/Scn2a/Scn8a", 50.0, "mS/cm2", "fast voltage-gated Na+ (Traub kinetics)"),
    "kdr":    ("Kcnb1 (Kv2.1)", 6.0, "mS/cm2", "delayed-rectifier K+"),
    "kv3":    ("Kcnc1 (Kv3.1)", 12.0, "mS/cm2", "fast high-threshold K+ (narrow spikes, fast firing)"),
    "km":     ("Kcnq2/Kcnq3", 0.12, "mS/cm2", "slow M current (spike-frequency adaptation)"),
    "hcn":    ("Hcn1", 0.06, "mS/cm2", "hyperpolarization-activated cation current (sag)"),
    "cav":    ("Cacna1c/Cacna1a", 0.08, "mS/cm2", "high-voltage-activated Ca2+"),
    "sk":     ("Kcnn2", 0.4, "mS/cm2", "Ca2+-activated K+ (afterhyperpolarization)"),
    "kir2":   ("Kcnj2", 0.06, "mS/cm2", "strong inward rectifier K+ (neuronal)"),
    "kir41":  ("Kcnj10 (Kir4.1)", 1.0, "mS/cm2", "weak inward rectifier K+ (glial K+ uptake)"),
    "k2p":    ("Kcnk1/Kcnk2 (TWIK-1/TREK-1)", 0.5, "mS/cm2", "two-pore K+ leak (passive conductance)"),
    "nalcn":  ("Nalcn", 0.012, "mS/cm2", "Na+ leak"),
    "clleak": ("Clcn2", 0.02, "mS/cm2", "Cl- leak"),
    "pump":   ("Atp1a1/Atp1a2/Atp1a3", 4.5, "uA/cm2", "Na/K-ATPase maximal current"),
    "eaat":   ("Slc1a2 (GLT-1)", 2.0, "uA/cm2", "glutamate transporter maximal current"),
    "cx36":   ("Gjd2 (Cx36)", 1.0, "nS", "neuronal gap junction"),
    "cx43":   ("Gja1 (Cx43)", 120.0, "nS", "astroglial gap junction (strong: astrocytes form an isopotential syncytium)"),
    "ampa":   ("Gria1/Gria2", 1.0, "x", "AMPA receptor expression (scales incoming excitation)"),
    "cpampa": ("Gria2-lacking AMPA", 1.0, "x", "Ca2+-permeable AMPA fraction"),
    "nmda":   ("Grin1/Grin2b", 1.0, "x", "NMDA receptor expression"),
    "gabaa":  ("Gabra1", 1.0, "x", "GABA_A receptor expression"),
    "glycol": ("Pfkfb3/Ldha/Slc16a3", 1.0, "x", "glycolysis and lactate export"),
    "oxphos": ("Mito (Cox4i1, Slc16a7)", 1.0, "x", "oxidative ATP from lactate, lactate import"),
    # added for the atlas fits (stage 2): both are absent (0) in the base profiles, so earlier
    # studies are unchanged
    "kv1":    ("Kcna1/Kcna2 (Kv1.1/1.2)", 1.0, "mS/cm2", "D-type K+: low threshold, slowly inactivating (raises spike threshold)"),
    "bk":     ("Kcnma1 (BK)", 1.0, "mS/cm2", "big-conductance Ca2+- and voltage-activated K+ (fast repolarization)"),
}
PART_NAMES = tuple(PARTS)
# Parts that existed before kv1 and bk were added. Expression jitter for these is drawn from the
# population's generator exactly as before, so every seeded tissue built before the addition is
# rebuilt identically; later parts draw their jitter from a separate, seed-derived stream.
N_LEGACY_PARTS = PART_NAMES.index("kv1")


@dataclass(frozen=True)
class Profile:
    """A cell type: expression level of every part (1.0 = reference density), plus size and
    transmitter. Missing parts are 0."""

    name: str
    expr: dict
    area_cm2: float = 2.0e-4          # membrane area (capacitance = area x 1 uF/cm2)
    volume_pl: float = 4.0            # cytosolic volume for ion and ATP bookkeeping
    transmitter: str = "none"         # "glutamate", "gaba" or "none"
    vt: float = -58.0                 # Nav/Kdr kinetic offset (Pospischil V_T)
    kin: float = 1.0                  # Nav inactivation / Kdr rate factor (lower = broader spikes)
    vt_k: float | None = None         # Kdr's own kinetic offset; None = same as vt

    def level(self, part: str) -> float:
        return float(self.expr.get(part, 0.0))

    def vector(self) -> np.ndarray:
        return np.array([self.level(p) for p in PART_NAMES])

    def with_transmitter(self, t: str) -> "Profile":
        return replace(self, transmitter=t, name=f"{self.name}_{'E' if t == 'glutamate' else 'I'}")


NEURON = Profile(
    "neuron",
    {"nav": 0.8, "kdr": 1.0, "kv3": 0.1, "km": 0.5, "hcn": 0.12, "cav": 0.5, "sk": 0.15,
     "kir2": 0.3, "k2p": 0.02, "nalcn": 0.8, "clleak": 0.5, "pump": 1.0, "cx36": 0.1,
     "ampa": 1.0, "nmda": 1.0, "gabaa": 1.0, "glycol": 0.3, "oxphos": 1.0},
    area_cm2=1.6e-4, volume_pl=5.0, transmitter="glutamate", kin=0.5)

# First differentiation step inside the neuronal organism. A cortical circuit needs both a
# glutamatergic and a GABAergic neuron, so the base neuron splits once here; every further
# subclass (IT/ET, PV/SST/VIP/Lamp5) is a later move in the same expression space.
NEURON_E = replace(NEURON, name="neuron_E", transmitter="glutamate", expr=dict(NEURON.expr, km=0.58))
NEURON_I = replace(
    NEURON, name="neuron_I", transmitter="gaba", kin=1.0, area_cm2=1.1e-4, volume_pl=3.0,
    expr=dict(NEURON.expr, kv3=1.0, kdr=1.5, km=0.0, sk=0.05, hcn=0.05, cx36=1.0, nav=1.0))

ASTROCYTE = Profile(
    "astrocyte",
    {"kdr": 0.05, "kir41": 0.65, "k2p": 0.75, "nalcn": 2.6, "clleak": 0.8, "pump": 1.6,
     "eaat": 1.0, "cx43": 1.0, "gabaa": 0.1, "glycol": 1.0, "oxphos": 0.4},
    # balanced Kir4.1 + K2P gives a near-linear passive I-V; a Na+ leak balanced by the pump sets
    # rest a few mV above E_K (profile from the Gemini package; three per patch in the tissue)
    area_cm2=2.2e-4, volume_pl=5.0, transmitter="none")

PROGENITOR = Profile(
    "progenitor",
    {"nav": 0.06, "kdr": 0.6, "km": 0.1, "kir41": 0.06, "k2p": 0.08, "nalcn": 0.3,
     "clleak": 0.3, "pump": 0.4, "ampa": 0.6, "cpampa": 1.0, "gabaa": 0.4, "glycol": 0.6,
     "oxphos": 0.6},
    area_cm2=1.4e-5, volume_pl=0.8, transmitter="none")

BASE_TYPES = {"neuron": NEURON, "astrocyte": ASTROCYTE, "progenitor": PROGENITOR}
CELL_TYPES = {"neuron_E": NEURON_E, "neuron_I": NEURON_I, "astrocyte": ASTROCYTE, "progenitor": PROGENITOR}


# ---------------------------------------------------------------------------
# Population of cells: all state as arrays
# ---------------------------------------------------------------------------

def _side_stream(rng: np.random.Generator) -> np.random.Generator:
    """A generator derived from ``rng``'s current state without drawing from it: the bit
    generator jumped far ahead (all NumPy versions this package supports), or, for a bit
    generator that cannot jump, one seeded from a digest of its state."""
    bg = rng.bit_generator
    if hasattr(bg, "jumped"):
        return np.random.Generator(bg.jumped())
    import hashlib
    digest = hashlib.sha256(repr(bg.state).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _vtrap(x, y):
    """x / (exp(x/y) - 1) without the 0/0 at x = 0."""
    small = np.abs(x / y) < 1e-6
    return np.where(small, y * (1.0 - x / y / 2.0), x / np.expm1(np.where(small, 1.0, x) / y))


class ExcitatoryDelays:
    """Delay selected fixed E→E conductances. Short-term release stays at emission."""

    def __init__(self, weights, masks, steps):
        if len(masks) != len(steps) or not len(steps) or min(steps) < 1:
            raise ValueError("Match each delay mask to a positive number of integration steps")
        selected = np.sum(masks, axis=0)
        if np.any(selected > 1):
            raise ValueError("A synapse can have only one delay")
        self.immediate = np.where(selected, 0.0, weights)
        self.weights = [(delay, np.where(mask, weights, 0.0)) for mask, delay in zip(masks, steps)]
        self.pending = np.zeros((max(steps) + 1, weights.shape[0]))
        self.head = 0

    def deliver(self):
        arrived = self.pending[self.head].copy()
        self.pending[self.head].fill(0.0)
        return arrived

    def schedule(self, sources, release):
        for delay, weights in self.weights:
            slot = (self.head + delay) % len(self.pending)
            self.pending[slot] += weights[:, sources] @ release

    def advance(self):
        self.head = (self.head + 1) % len(self.pending)


@dataclass
class Population:
    profiles: list
    patch: np.ndarray                    # int[n]: which extracellular patch each cell sits in
    n_patches: int
    ecs_volume_pl: np.ndarray            # float[n_patches]
    patch_edges: np.ndarray = None       # (m, 2) neighbouring patches (diffusion, astro coupling)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    jitter: float = 0.0                  # lognormal sd of each cell's expression around its profile

    def __post_init__(self) -> None:
        n = self.n = len(self.profiles)
        self.type_name = np.array([p.name for p in self.profiles])
        expr = np.array([p.vector() for p in self.profiles])
        if self.jitter > 0:
            fac = np.ones_like(expr)
            fac[:, :N_LEGACY_PARTS] = self.rng.lognormal(0.0, self.jitter, (n, N_LEGACY_PARTS))
            if expr.shape[1] > N_LEGACY_PARTS:
                extra = _side_stream(self.rng)
                fac[:, N_LEGACY_PARTS:] = extra.lognormal(0.0, self.jitter, (n, expr.shape[1] - N_LEGACY_PARTS))
            expr = expr * fac
        self.expr = expr
        ref = np.array([PARTS[k][1] for k in PART_NAMES])
        g = expr * ref
        col = {k: i for i, k in enumerate(PART_NAMES)}
        self.g = {k: g[:, col[k]] for k in PART_NAMES}
        self.lvl = {k: expr[:, col[k]] for k in PART_NAMES}
        self.area = np.array([p.area_cm2 for p in self.profiles])
        self.vol = np.array([p.volume_pl for p in self.profiles])
        self.vt = np.array([p.vt for p in self.profiles])
        self.kin = np.array([p.kin for p in self.profiles])
        self.vt_k = np.array([p.vt if p.vt_k is None else p.vt_k for p in self.profiles])
        self.is_exc = np.array([p.transmitter == "glutamate" for p in self.profiles])
        self.is_inh = np.array([p.transmitter == "gaba" for p in self.profiles])
        self.is_neuron = self.is_exc | self.is_inh
        self.is_astro = np.array([p.name.startswith("astrocyte") for p in self.profiles])
        self.is_prog = np.array([p.name.startswith("progenitor") for p in self.profiles])
        # state
        self.v = np.where(self.is_neuron, -70.0, -85.0) + self.rng.normal(0, 1.0, n)
        self.m_h = np.full(n, 0.9)      # Nav inactivation h
        self.n_k = np.full(n, 0.02)     # Kdr n
        self.n_3 = np.full(n, 0.01)     # Kv3 activation
        self.p_m = np.full(n, 0.05)     # M current p
        self.q_h = np.full(n, 0.1)      # HCN q
        self.a_d = np.full(n, 0.1)      # Kv1 activation a
        self.b_d = np.full(n, 0.9)      # Kv1 inactivation b
        self.m_bk = np.zeros(n)         # BK open fraction
        self.ca = np.full(n, 5e-5)      # mM free Ca2+ near membrane
        self.k_i = np.full(n, 130.0)
        self.na_i = np.full(n, 10.0)
        self.k_o = np.full(self.n_patches, 3.5)
        self.glu_o = np.zeros(self.n_patches)      # spillover glutamate (uM-scale, arbitrary)
        self.lac_o = np.full(self.n_patches, 1.0)  # mM extracellular lactate
        self.glc_supply = np.ones(self.n_patches)  # vascular glucose supply (1 = normal)
        self.lac_i = np.full(n, 1.0)
        self.atp = np.full(n, 3.0)                 # mM
        self.astro_ca = np.zeros(n)                # slow astrocyte Ca2+ (mGluR-driven), arbitrary units
        self.diff_signal = np.zeros(n)             # progenitor activity integral (Ca2+ via CP-AMPA)
        # synaptic state (dense, n x n, rows = post)
        self.w_ampa = np.zeros((n, n))
        self.w_gaba = np.zeros((n, n))
        self.conn = np.zeros((n, n), dtype=bool)
        self.plastic = np.zeros((n, n), dtype=bool)   # E->E synapses with STDP + STP
        self.s_ampa = np.zeros(n)
        self.s_nmda = np.zeros(n)
        self.s_gaba = np.zeros(n)
        self.stp_u = np.full(n, STP_U)
        self.stp_x = np.ones(n)
        self.tr_pre = np.zeros(n)
        self.tr_post = np.zeros(n)
        self.tr_post2 = np.zeros(n)                    # slow post trace (triplet rule)
        self.rate_est = np.zeros(n)                    # Hz, slow running estimate for scaling
        self.gj_pairs = np.zeros((0, 2), dtype=int)
        self.gj_g = np.zeros(0)                        # nS
        self.refractory = np.zeros(n)
        self.t = 0.0
        self.excitatory_delays = None
        self.ledger = {"glucose_in": 0.0, "lactate_oxidized": 0.0, "stock_start": None}

    # ---- wiring helpers -------------------------------------------------------------
    def add_gap_junctions(self, pairs: np.ndarray, part: str) -> None:
        a, b = pairs[:, 0], pairs[:, 1]
        g = PARTS[part][1] * np.minimum(self.lvl[part][a], self.lvl[part][b])
        keep = g > 0
        self.gj_pairs = np.vstack([self.gj_pairs, pairs[keep]])
        self.gj_g = np.concatenate([self.gj_g, g[keep]])

    def gj_mask(self, part_cells: np.ndarray, scale: float) -> None:
        """Scale gap junctions touching the given cells (e.g. 0 for a connexin knockout)."""
        hit = part_cells[self.gj_pairs[:, 0]] | part_cells[self.gj_pairs[:, 1]]
        self.gj_g = np.where(hit, self.gj_g * scale, self.gj_g)

    # ---- dynamics -----------------------------------------------------------------
    def step(self, dt: float, i_ext: np.ndarray, beta_drive: np.ndarray, *,
             learn: bool = False, a_plus: float = 0.02, a_minus: float = 0.007,
             w_max: float = 0.012) -> np.ndarray:
        """Advance every cell by dt (ms). i_ext and beta_drive are uA/cm2 per cell.
        Returns the boolean spike vector.

        Learning (E->E only) is the minimal triplet STDP rule of Pfister & Gerstner (2006):
        a presynaptic spike depresses by ``a_minus`` x fast post trace; a postsynaptic spike
        potentiates by ``a_plus`` x pre trace x slow post trace. This makes plasticity
        BCM-like: a synapse onto a cell firing above a threshold rate (about 12 Hz with the
        default ratio) strengthens, below it weakens, in proportion to the presynaptic rate, so
        co-active groups wire together. Updates are additive with hard bounds [0, w_max]."""
        if learn and self.excitatory_delays is not None:
            raise ValueError("Install delayed synapses after training")
        v = self.v
        g = self.g
        vt = self.vt
        u = v - vt

        e_k_o = self.k_o[self.patch]
        e_k = RT_F * np.log(e_k_o / self.k_i)
        e_na = RT_F * np.log(NA_O / self.na_i)

        # --- Nav / Kdr (Pospischil 2008, Traub kinetics) ---
        a_m = 0.32 * _vtrap(-(u - 13.0), 4.0)
        b_m = 0.28 * _vtrap(u - 40.0, 5.0)
        m_inf = a_m / (a_m + b_m)
        a_h = 0.128 * np.exp(-(u - 17.0) / 18.0)
        b_h = 4.0 / (1.0 + np.exp(-(u - 40.0) / 5.0))
        uk = v - self.vt_k
        a_n = 0.032 * _vtrap(-(uk - 15.0), 5.0)
        b_n = 0.5 * np.exp(-(uk - 10.0) / 40.0)
        h_inf, tau_h = a_h / (a_h + b_h), 1.0 / ((a_h + b_h) * self.kin)
        n_inf, tau_n = a_n / (a_n + b_n), 1.0 / ((a_n + b_n) * self.kin)
        self.m_h = h_inf + (self.m_h - h_inf) * np.exp(-dt / tau_h)
        self.n_k = n_inf + (self.n_k - n_inf) * np.exp(-dt / tau_n)
        # --- Kv3: fast, high threshold ---
        n3_inf = 1.0 / (1.0 + np.exp(-(v + 5.0) / 9.0))
        tau_3 = 0.3 + 1.5 / (1.0 + np.exp((v + 10.0) / 10.0))
        self.n_3 = n3_inf + (self.n_3 - n3_inf) * np.exp(-dt / tau_3)
        # --- M current ---
        p_inf = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))
        tau_p = 600.0 / (3.3 * np.exp((v + 35.0) / 20.0) + np.exp(-(v + 35.0) / 20.0))
        self.p_m = p_inf + (self.p_m - p_inf) * np.exp(-dt / tau_p)
        # --- HCN ---
        q_inf = 1.0 / (1.0 + np.exp((v + 82.0) / 7.0))
        tau_q = 40.0 + 100.0 / (np.exp((v + 75.0) / 15.0) + np.exp(-(v + 75.0) / 15.0))
        self.q_h = q_inf + (self.q_h - q_inf) * np.exp(-dt / tau_q)
        # --- Cav (instantaneous) + SK ---
        mca = 1.0 / (1.0 + np.exp(-(v + 20.0) / 9.0))
        g_ca = g["cav"] * mca * mca
        sk_open = self.ca ** 2 / (self.ca ** 2 + 4e-4 ** 2)
        # --- Kv1 (D-type; Golomb et al. 2007) ---
        a_inf = 1.0 / (1.0 + np.exp(-(v + 50.0) / 20.0))
        b_inf = 1.0 / (1.0 + np.exp((v + 70.0) / 6.0))
        self.a_d = a_inf + (self.a_d - a_inf) * np.exp(-dt / 2.0)
        self.b_d = b_inf + (self.b_d - b_inf) * np.exp(-dt / 150.0)
        # --- BK: half-activation falls ~40 mV per decade of Ca2+. BK sits in nanodomains of Cav
        # channels (Fakler & Adelman 2008), so it sees the bulk near-membrane Ca2+ plus a local
        # term that follows Cav opening instantly (about 2 uM with every Cav open) ---
        ca_nano = self.ca + 2e-3 * self.lvl["cav"] * mca * mca
        v_half = 30.0 - 40.0 * np.log10(ca_nano / 4e-4)
        bk_inf = 1.0 / (1.0 + np.exp(-(v - v_half) / 12.0))
        self.m_bk = bk_inf + (self.m_bk - bk_inf) * np.exp(-dt / 1.0)
        # --- inward rectifiers (open fraction depends on V - E_K and on [K+]o) ---
        kir2_open = np.sqrt(e_k_o / 3.5) / (1.0 + np.exp((v - e_k - 10.0) / 6.0))
        kir41_open = np.sqrt(e_k_o / 3.5) / (1.0 + np.exp((v - e_k - 40.0) / 25.0))

        gK = (g["kdr"] * self.n_k ** 4 + g["kv3"] * self.n_3 ** 2 + g["km"] * self.p_m
              + g["sk"] * sk_open + g["kir2"] * kir2_open + g["kir41"] * kir41_open + g["k2p"]
              + g["kv1"] * self.a_d ** 3 * self.b_d + g["bk"] * self.m_bk)
        gNa = g["nav"] * m_inf ** 3 * self.m_h + g["nalcn"]
        g_hcn = g["hcn"] * self.q_h
        f_na_h = 0.44                     # HCN Na share (reversal ~ -30 mV)

        # --- synapses ---
        mg = 1.0 / (1.0 + MG_O / 3.57 * np.exp(-0.062 * v))
        g_ampa = self.lvl["ampa"] * self.s_ampa
        g_nmda = self.lvl["nmda"] * 0.35 * self.s_nmda * mg
        g_exc = g_ampa + g_nmda          # cation: 0.6 Na / 0.4 K by charge (reversal ~ -5 mV)
        g_gaba = self.lvl["gabaa"] * self.s_gaba

        # --- pump and transporter currents (uA/cm2, outward positive) ---
        na3 = self.na_i ** 1.5
        i_pump = g["pump"] * (self.atp / (self.atp + 0.5)) * na3 / (na3 + 10.0 ** 1.5) \
            * e_k_o / (e_k_o + 3.0)
        glu = self.glu_o[self.patch]
        i_eaat = -g["eaat"] * glu / (glu + 20.0) * np.clip((-v - 20.0) / 70.0, 0.0, 1.5)

        # --- gap junctions (uA/cm2) ---
        i_gj = np.zeros(self.n)
        if len(self.gj_g):
            a, b = self.gj_pairs[:, 0], self.gj_pairs[:, 1]
            cur = self.gj_g * (v[a] - v[b]) * 1e-6          # uA
            i_gj = (np.bincount(a, cur, self.n) - np.bincount(b, cur, self.n)) / self.area

        g_tot = gK + gNa + g_hcn + g_ca + g["clleak"] + g_exc + g_gaba
        drive = (gK * e_k + gNa * e_na + g_hcn * (f_na_h * e_na + (1 - f_na_h) * e_k)
                 + g_ca * E_CA + g["clleak"] * E_CL
                 + g_exc * (0.6 * e_na + 0.4 * e_k) + g_gaba * E_CL
                 - i_pump - i_eaat - i_gj + i_ext + beta_drive)
        v_new = (v + dt * drive) / (1.0 + dt * g_tot)

        # --- ion bookkeeping (currents at the new voltage) ---
        to_pa = self.area * 1e6                              # uA/cm2 -> pA
        i_k = (gK * (v_new - e_k) + (1 - f_na_h) * g_hcn * (v_new - e_k)
               + 0.4 * g_exc * (v_new - e_k) - 2.0 * i_pump)
        i_na = (gNa * (v_new - e_na) + f_na_h * g_hcn * (v_new - e_na)
                + 0.6 * g_exc * (v_new - e_na) + 3.0 * i_pump)
        cycles = -i_eaat / 2.0                               # EAAT cycles in charge units
        i_k = i_k + cycles                                   # 1 K+ out per cycle
        i_na = i_na - 3.0 * cycles                           # 3 Na+ in per cycle
        # gap-junction current is carried by K+ (the main cytosolic cation) from one cytosol
        # straight into another: it changes [K+]i on both sides but never touches [K+]o
        dk_i = -(i_k + i_gj) * to_pa * dt * FLUX / self.vol
        dna_i = -i_na * to_pa * dt * FLUX / self.vol
        self.k_i = np.clip(self.k_i + dk_i, 60.0, 160.0)
        # astrocyte endfeet: Kir4.1 on perivascular endfeet hands excess K+ to the blood
        # (spatial buffering's sink), so K+ taken up from the extracellular space can leave
        self.k_i -= dt * ENDFOOT_RATE * self.is_astro * self.lvl["kir41"] * (self.k_i - K_I_REST)
        self.na_i = np.clip(self.na_i + dna_i, 3.0, 80.0)
        k_out_pa = np.bincount(self.patch, i_k * to_pa, self.n_patches)
        self.k_o = self.k_o + k_out_pa * dt * FLUX / self.ecs_volume_pl
        # [K+]o: diffusion between patches and slow washout to the vascular bath (3.5 mM)
        if self.patch_edges is not None and len(self.patch_edges):
            pa, pb = self.patch_edges[:, 0], self.patch_edges[:, 1]
            fl = 2e-4 * dt * (self.k_o[pb] - self.k_o[pa])
            self.k_o = self.k_o + np.bincount(pa, fl, self.n_patches) - np.bincount(pb, fl, self.n_patches)
        self.k_o = np.clip(self.k_o + dt * 1e-4 * (3.5 - self.k_o), 1.0, 40.0)
        # glutamate uptake by transporters, slow passive clearance
        uptake = np.bincount(self.patch, cycles * to_pa, self.n_patches) * 0.02
        self.glu_o = np.maximum(0.0, self.glu_o - dt * uptake / self.ecs_volume_pl - dt * 2e-4 * self.glu_o)

        # --- Ca2+ near membrane ---
        cp = self.lvl["cpampa"] * g_ampa * np.maximum(0.0, -v_new)   # Ca2+ entry via CP-AMPA
        i_ca = g_ca * (v_new - E_CA)
        self.ca = np.maximum(1e-6, self.ca + dt * (-2e-5 * i_ca + 1e-7 * cp - (self.ca - 5e-5) / 80.0))
        self.diff_signal += dt * 1e-3 * cp * self.is_prog
        self.astro_ca += dt * (2e-3 * glu * self.is_astro - self.astro_ca / 4000.0)

        # --- ATP: pump cost + basal, made from lactate (oxidative) and glucose (glycolytic) ---
        pump_mM = i_pump * to_pa * dt * FLUX / self.vol
        basal = 2e-5 * dt
        room = np.clip(1.0 - self.atp / 4.0, 0.0, 1.0)
        glc = self.glc_supply[self.patch]
        gly = self.lvl["glycol"] * 6e-4 * dt * glc * room            # mM glucose per ms
        lac_ox = self.lvl["oxphos"] * 1.5e-4 * dt * self.lac_i / (self.lac_i + 0.5) * room
        lac_ox = np.minimum(lac_ox, self.lac_i)
        self.atp = np.clip(self.atp - pump_mM - basal + 2.0 * gly + 14.0 * lac_ox, 0.0, 5.0)
        # glycolysis makes 2 lactate per glucose; astrocytes export it, everyone can import
        self.lac_i = self.lac_i + 2.0 * gly - lac_ox
        mct = 2e-4 * dt * (self.lac_i - self.lac_o[self.patch])
        mct = np.where(self.lvl["glycol"] > 0.8, np.maximum(mct, 0.0) * 4.0 + np.minimum(mct, 0.0), mct)
        mct = np.where(self.lvl["oxphos"] > 0.8, mct + np.minimum(mct, 0.0) * 2.0, mct)
        self.lac_i = np.maximum(0.0, self.lac_i - mct)
        self.lac_o = self.lac_o + np.bincount(self.patch, mct * self.vol, self.n_patches) / self.ecs_volume_pl
        self.ledger["glucose_in"] += float((gly * self.vol).sum())
        self.ledger["lactate_oxidized"] += float((lac_ox * self.vol).sum())

        # --- spikes ---
        self.refractory = np.maximum(0.0, self.refractory - dt)
        spiked = (v_new > 0.0) & (v <= 0.0) & (self.refractory <= 0.0) & self.is_neuron
        self.refractory[spiked] = 1.0
        self.v = v_new
        self.t += dt

        # --- synaptic currents decay, then spikes deliver ---
        self.s_ampa *= np.exp(-dt / 3.0)
        self.s_nmda *= np.exp(-dt / 80.0)
        self.s_gaba *= np.exp(-dt / TAU_GABA)
        delays = self.excitatory_delays
        if delays is not None:
            arrived = delays.deliver()
            self.s_ampa += arrived
            self.s_nmda += arrived
        self.stp_u = STP_U + (self.stp_u - STP_U) * np.exp(-dt / STP_TAU_F)
        self.stp_x = 1.0 + (self.stp_x - 1.0) * np.exp(-dt / STP_TAU_D)
        self.tr_pre *= np.exp(-dt / 16.8)
        self.tr_post *= np.exp(-dt / 33.7)
        self.tr_post2 *= np.exp(-dt / 125.0)
        self.rate_est *= np.exp(-dt / 2000.0)
        if spiked.any():
            idx = np.flatnonzero(spiked)
            self.rate_est[idx] += 1000.0 / 2000.0
            exc = idx[self.is_exc[idx]]
            inh = idx[self.is_inh[idx]]
            if len(exc):
                # short-term plasticity: facilitation u, depression x (per presynaptic cell)
                self.stp_u[exc] += STP_U * (1.0 - self.stp_u[exc])
                eff = self.stp_u[exc] * self.stp_x[exc]
                self.stp_x[exc] -= eff
                rel = eff / STP_NORM                  # release relative to the resting efficacy
                pl_e = self.plastic[:, exc]
                # facilitation/depression applies to recurrent E->E synapses only (Mongillo 2008);
                # E->I and E->glia synapses release at the resting rate
                if delays is None:
                    weights = self.w_ampa[:, exc]
                else:
                    weights = delays.immediate[:, exc]
                    delays.schedule(exc, rel)
                inc = (weights * pl_e) @ rel + (weights * ~pl_e).sum(axis=1)
                self.s_ampa += inc
                self.s_nmda += inc
                self.glu_o += np.bincount(self.patch[exc], None, self.n_patches) * 0.4 / self.ecs_volume_pl
                if learn:
                    # pre spike: depress by post trace; post spike (below): potentiate by pre trace
                    pl = self.plastic[:, exc]
                    self.w_ampa[:, exc] = np.maximum(
                        0.0, self.w_ampa[:, exc] - a_minus * w_max * self.tr_post[:, None] * pl)
            if len(inh):
                self.s_gaba += self.w_gaba[:, inh].sum(axis=1)
            # spikes in the same time step count as pre-before-post ("fire together, wire together"):
            # the presynaptic trace is raised before potentiation is computed, while depression
            # (applied above at the presynaptic spike) used the postsynaptic trace before this step
            self.tr_pre[idx] += 1.0
            if learn:
                post = idx[self.is_exc[idx]]
                if len(post):
                    pl = self.plastic[post, :]
                    o2 = self.tr_post2[post][:, None]          # slow post trace before this spike
                    self.w_ampa[post, :] = np.minimum(
                        w_max, self.w_ampa[post, :] + a_plus * w_max * self.tr_pre[None, :] * o2 * pl)
            self.tr_post[idx] += 1.0
            self.tr_post2[idx] += 1.0
        if delays is not None:
            delays.advance()
        return spiked

    def synaptic_scaling(self, target_hz: float, rate: float = 0.02) -> None:
        """Homeostasis on incoming plastic E weights, in two parts:
        - a synaptic budget per cell (heterosynaptic competition): each row of plastic weights is
          renormalised to its budget, so inputs that STDP strengthened gain at the expense of the
          others and assemblies become more selective instead of merely stronger;
        - the budget itself scales slowly toward a target firing rate (Turrigiano scaling);
          with ``rate=0`` the budget is fixed, so learning can only move weight between a
          cell's inputs and can never raise its total excitatory drive."""
        if self.excitatory_delays is not None:
            raise ValueError("Install delayed synapses after training")
        post = np.flatnonzero(self.is_exc)
        pl = self.plastic[post, :]
        w = np.where(pl, self.w_ampa[post, :], 0.0)
        if not hasattr(self, "budget"):
            self.budget = w.sum(axis=1)
        f = 1.0 + rate * (target_hz - self.rate_est[post]) / max(target_hz, 1e-6)
        self.budget = self.budget * np.clip(f, 0.9, 1.1)
        tot = w.sum(axis=1)
        k = np.where(tot > 0, self.budget / np.maximum(tot, 1e-12), 1.0)
        self.w_ampa[post, :] = np.where(pl, w * k[:, None], self.w_ampa[post, :])

    def stock(self) -> float:
        """Total lactate-equivalent carbon in cells and extracellular space (for the ledger)."""
        return float((self.lac_i * self.vol).sum() + (self.lac_o * self.ecs_volume_pl).sum())


# ---------------------------------------------------------------------------
# Single-cell electrophysiology protocol (Allen/BICCN-style step currents)
# ---------------------------------------------------------------------------

STEPS_PA = np.array([-100, -50, -20, 0, 20, 40, 60, 80, 100, 150, 200, 250, 300, 400, 500, 700])


def ephys_batch(cells: list[tuple[Profile, np.ndarray | None]], *, dt: float = 0.025,
                settle_ms: float = 1500.0, step_ms: float = 1000.0) -> list[dict]:
    """Allen/BICCN-style step-current protocol for many isolated cells at once.

    ``cells`` is a list of (profile, expression factor or None); the factor multiplies the
    profile's expression vector (used to sample variants around a type). Every (cell, step)
    pair is simulated as its own independent cell in one population."""
    n_s = len(STEPS_PA)
    profs = [p for p, _ in cells for _ in range(n_s)]
    pop = Population(profs, patch=np.zeros(len(profs), dtype=int), n_patches=1,
                     ecs_volume_pl=np.array([1e9]), rng=np.random.default_rng(0))
    ref = np.array([PARTS[k][1] for k in PART_NAMES])
    for c, (_, fac) in enumerate(cells):
        if fac is not None:
            pop.expr[c * n_s:(c + 1) * n_s] *= fac
    for i, k in enumerate(PART_NAMES):
        pop.g[k] = pop.expr[:, i] * ref[i]
        pop.lvl[k] = pop.expr[:, i]
    zero = np.zeros(pop.n)
    for _ in range(int(settle_ms / dt)):
        pop.step(dt, zero, zero)
    rest = pop.v.copy()
    i_dens = np.tile(STEPS_PA, len(cells)) * 1e-6 / pop.area
    n_t = int(step_ms / dt)
    trace = np.empty((n_t, pop.n), dtype=np.float32)
    spikes = [[] for _ in range(pop.n)]
    for k in range(n_t):
        s = pop.step(dt, i_dens, zero)
        trace[k] = pop.v
        for j in np.flatnonzero(s):
            spikes[j].append(k * dt)
    return [measure_steps(prof.name, trace[:, c * n_s:(c + 1) * n_s], rest[c * n_s:(c + 1) * n_s],
                          spikes[c * n_s:(c + 1) * n_s], dt, step_ms) for c, (prof, _) in enumerate(cells)]


def measure_steps(name: str, tr: np.ndarray, rs: np.ndarray, sp: list, dt: float, step_ms: float) -> dict:
    """Features of one cell from its step responses: ``tr`` is (time, step) somatic voltage during the
    steps of ``STEPS_PA``, ``rs`` the voltage before the step, ``sp`` the spike times per step (ms)."""
    j20, j100, jp, j0 = (int(np.where(STEPS_PA == x)[0][0]) for x in (-20, -100, 100, 0))
    last = int(100 / dt)
    # every response is measured against the same cell given 0 pA at the same moment, so slow
    # ion and ATP drift cancels (this matters for low-resistance cells such as astrocytes)
    ref = tr[:, j0]
    dv = (tr[-last:, j20] - ref[-last:]).mean()
    rin = dv / -20.0 * 1e3
    tau = float(np.argmax(tr[:, j20] - ref <= 0.632 * dv) * dt) if dv < -0.05 else 0.0
    v100 = tr[:, j100] - ref
    sag = float((v100.min() - v100[-last:].mean()) / v100.min()) if v100.min() < -1 else 0.0
    counts = np.array([len(x) for x in sp])
    fired = np.flatnonzero((counts > 0) & (STEPS_PA > 0))
    rheo = float(STEPS_PA[fired[0]]) if len(fired) else float("nan")
    feat = {"type": name, "rest_mV": float(rs[j20]), "input_resistance_MOhm": float(rin),
            "tau_ms": tau, "sag_ratio": sag, "rheobase_pA": rheo,
            "max_rate_Hz": float(counts.max() * 1000.0 / step_ms), "spiking": bool(len(fired)),
            "fi_slope_Hz_per_pA": float("nan"), "ap_threshold_mV": float("nan"), "ap_peak_mV": float("nan"),
            "ap_halfwidth_ms": float("nan"), "ahp_mV": float("nan"), "adaptation_index": float("nan"),
            "rectification": float((tr[-last:, jp] - ref[-last:]).mean() / 100.0
                                   / ((tr[-last:, j100] - ref[-last:]).mean() / -100.0))}
    if len(fired):
        j = fired[0]
        k0 = int(sp[j][0] / dt)
        seg = tr[max(0, k0 - int(5 / dt)): k0 + int(10 / dt), j].astype(float)
        thr = float(seg[int(np.argmax(np.diff(seg) / dt > 20.0))])
        peak = float(seg.max())
        above = np.flatnonzero(seg >= thr + 0.5 * (peak - thr))
        jm = int(np.argmax(counts))
        isi = np.diff(sp[jm])
        k2 = min(len(STEPS_PA) - 1, int(np.searchsorted(STEPS_PA, rheo + 100)))
        feat.update({"ap_threshold_mV": thr, "ap_peak_mV": peak,
                     "ap_halfwidth_ms": float((above[-1] - above[0] + 1) * dt) if len(above) else float("nan"),
                     "ahp_mV": float(seg[int(np.argmax(seg)):].min() - thr),
                     "adaptation_index": float(np.mean(np.diff(isi) / (isi[1:] + isi[:-1]))) if len(isi) > 2 else 0.0,
                     "fi_slope_Hz_per_pA": float((counts[k2] - counts[j]) * 1000.0 / step_ms / max(STEPS_PA[k2] - rheo, 1))})
    return feat


def ephys_features(profile: Profile) -> dict:
    return ephys_batch([(profile, None)])[0]


# Literature targets (ranges) for the base cells and for the atlas anchors they should be able to
# reach. Neuronal values: cortical slice recordings (pyramidal vs fast-spiking PV); astrocyte:
# passive hippocampal/cortical astrocytes; progenitor: NG2 glia / OPCs.
TARGETS = {
    "neuron_E": {"rest_mV": (-78, -63), "input_resistance_MOhm": (80, 300), "ap_halfwidth_ms": (0.8, 2.0),
                 "max_rate_Hz": (20, 120), "spiking": True},
    "neuron_I": {"rest_mV": (-78, -63), "input_resistance_MOhm": (80, 350), "ap_halfwidth_ms": (0.25, 1.0),
                 "max_rate_Hz": (60, 400), "spiking": True},
    "astrocyte": {"rest_mV": (-95, -80), "input_resistance_MOhm": (1, 30), "spiking": False,
                  "rectification": (0.8, 1.25)},
    "progenitor": {"rest_mV": (-102, -80), "input_resistance_MOhm": (150, 1000), "spiking": False},
}


def score_features(feat: dict, target: dict) -> dict:
    res = {}
    for k, want in target.items():
        have = feat.get(k)
        if isinstance(want, tuple):
            ok = have is not None and np.isfinite(have) and want[0] <= have <= want[1]
        else:
            ok = have == want
        res[k] = {"value": have, "target": want, "ok": bool(ok)}
    res["all_ok"] = all(r["ok"] for r in res.values() if isinstance(r, dict))
    return res

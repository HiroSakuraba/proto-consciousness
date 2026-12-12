"""Stage 1 of the atlas plan: soma, axon initial segment and two dendrites.

Each cell is four compartments in a small tree:

* 0 soma;
* 1 axon initial segment (AIS), child of the soma;
* 2 first dendrite (basal dendrites of a pyramidal cell, the proximal half of an interneuron's
  dendrites), child of the soma;
* 3 second dendrite (the apical dendrite of a pyramidal cell, child of the soma; the distal
  half of an interneuron's dendrites, child of compartment 2).

The channel kinetics are those of ``cell_model.Population.step`` (same equations); each
compartment's density of a part is the cell's expression level times the part's reference
density (``cell_model.PARTS``) times a per-compartment factor (``DISTRIBUTION``). This module
simulates isolated cells for the step-current protocol only: ion concentrations are held at
their resting values (E_K, E_Na and the pump current fixed), and Ca2+ is tracked per
compartment for SK and BK. Each step solves the tree's linear system exactly (Hines
elimination), so the small AIS stays stable at dt = 0.025 ms.

Geometry comes from the Scala et al. 2021 morphology features (median per family): soma
radius, total and apical dendrite length, mean neurite radius, number of stems, maximum path
distance, and the AIS radius where it was traced. The constants below fill in what tracing
does not give; each is a stated choice, not a measurement:

* ``RA`` axial resistivity 150 ohm cm;
* ``AIS_LENGTH_UM`` 40 um, ``AIS_RADIUS_UM`` 0.5 um where the AIS was not traced (pyramidal cells);
* ``SPINE_FACTOR`` 2.0: spines double the membrane of pyramidal dendrites (interneurons 1.0);
* ``STEM_RADIUS_FACTOR`` 2.0: a stem is twice the mean neurite radius (dendrites taper);
* ``APICAL_TRUNK_RADIUS_UM`` 1.0.

The fit scales every dendritic coupling by one factor (``coupling``) and the AIS Nav density by
another (``ais_nav``), so these choices are not load-bearing beyond a factor of a few.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import cell_model as cm

N_COMP = 4
SOMA, AIS, DEND_A, DEND_B = range(N_COMP)
COMP_NAMES = ("soma", "ais", "dend_a", "dend_b")

RA = 150.0                    # ohm cm
AIS_LENGTH_UM = 40.0
AIS_RADIUS_UM = 0.5
SPINE_FACTOR = {"E": 2.0, "I": 1.0}
STEM_RADIUS_FACTOR = 2.0
APICAL_TRUNK_RADIUS_UM = 1.0

# resting concentrations (mM) used for the fixed reversals and the pump
K_I, NA_I, K_O, ATP = 130.0, 10.0, 3.5, 3.0
E_K = cm.RT_F * np.log(K_O / K_I)
E_NA = cm.RT_F * np.log(cm.NA_O / NA_I)
PUMP_REST = (ATP / (ATP + 0.5)) * NA_I ** 1.5 / (NA_I ** 1.5 + 10.0 ** 1.5) * K_O / (K_O + 3.0)

# per-compartment density factor of each part (missing entries: 1.0). Choices, with sources:
# Nav and Kv1 are concentrated in the AIS (Kole et al. 2008; Kole et al. 2007), Kv7 too (Pan et
# al. 2006); dendrites carry a fraction of the somatic Nav and K+ channels, and pyramidal apical
# dendrites carry more HCN (Magee 1998). The AIS Nav factor is refitted per family.
DISTRIBUTION = {
    AIS: {"nav": 10.0, "kv1": 10.0, "km": 3.0, "hcn": 0.0, "cav": 0.0, "sk": 0.0, "bk": 0.0},
    DEND_A: {"nav": 0.3, "kdr": 0.3, "kv3": 0.3, "km": 0.3, "kv1": 0.0, "bk": 0.5},
    DEND_B: {"nav": 0.2, "kdr": 0.2, "kv3": 0.2, "km": 0.3, "kv1": 0.0, "bk": 0.5},
}
APICAL_HCN = 3.0              # pyramidal apical HCN factor (interneuron distal dendrite: 1.0)


@dataclass(frozen=True)
class Morphology:
    area_cm2: tuple            # per compartment
    coupling_uS: tuple         # conductance to the parent (entry 0 unused)
    parent: tuple              # parent index (entry 0: -1)
    pyramidal: bool


def morphology_from_features(f: dict, pyramidal: bool, coupling: float = 1.0) -> Morphology:
    """Four-compartment geometry from Scala morphology features (one family's medians).

    ``f`` keys: ``soma radius``, ``dendrite total length``, ``"apical" total length``,
    ``dendrite mean neurite radius``, ``stems``, ``dendrite max path distance to soma`` and
    ``mean initial segment radius`` (lengths and radii in um; NaN where not traced)."""
    um = 1e-4                                   # cm per um
    r_s = float(f["soma radius"])
    r_m = float(f["dendrite mean neurite radius"])
    stems = max(float(f["stems"]), 1.0)
    total = float(f["dendrite total length"])
    max_path = float(f["dendrite max path distance to soma"])
    r_ais = f.get("mean initial segment radius", np.nan)
    r_ais = AIS_RADIUS_UM if r_ais is None or not np.isfinite(r_ais) else float(r_ais)
    spine = SPINE_FACTOR["E" if pyramidal else "I"]

    def axial_uS(radius_um, dist_um, n=1.0):
        return n * np.pi * (radius_um * um) ** 2 / (RA * dist_um * um) * 1e6

    a_soma = 4.0 * np.pi * r_s ** 2
    a_ais = 2.0 * np.pi * r_ais * AIS_LENGTH_UM
    g_ais = axial_uS(r_ais, AIS_LENGTH_UM / 2.0)
    r_p = STEM_RADIUS_FACTOR * r_m
    if pyramidal:
        apical = float(f['"apical" total length'])
        basal = max(total - apical, 0.1 * total)
        n_b = max(stems - 1.0, 1.0)
        a_a = 2.0 * np.pi * r_m * basal * spine
        g_a = axial_uS(r_p, basal / n_b / 2.0, n_b)
        a_b = 2.0 * np.pi * r_m * apical * spine
        g_b = axial_uS(APICAL_TRUNK_RADIUS_UM, max_path / 2.0)
        parent_b = SOMA
    else:
        half = total / 2.0
        per_stem = total / stems
        a_a = 2.0 * np.pi * r_m * half * spine
        g_a = axial_uS(r_p, per_stem / 4.0, stems)
        a_b = a_a
        g_b = axial_uS(r_m, per_stem / 2.0, stems)
        parent_b = DEND_A
    areas = tuple(a * um * um for a in (a_soma, a_ais, a_a, a_b))
    return Morphology(area_cm2=areas, coupling_uS=(0.0, g_ais, g_a * coupling, g_b * coupling),
                      parent=(-1, SOMA, SOMA, parent_b), pyramidal=pyramidal)


def soma_only(profile: cm.Profile) -> Morphology:
    """One compartment of the profile's area (the other three are vanishing and uncoupled):
    the same cell as ``cell_model``, for checking this simulator against it."""
    tiny = 1e-12
    return Morphology(area_cm2=(profile.area_cm2, tiny, tiny, tiny), coupling_uS=(0.0, 0.0, 0.0, 0.0),
                      parent=(-1, SOMA, SOMA, SOMA), pyramidal=False)


def densities(profile: cm.Profile, morph: Morphology, ais_nav: float = 1.0) -> dict:
    """mS/cm2 (uA/cm2 for the pump) of every part in every compartment: dict part -> (4,)."""
    out = {}
    for part in cm.PART_NAMES:
        base = profile.level(part) * cm.PARTS[part][1]
        fac = np.ones(N_COMP)
        for c in (AIS, DEND_A, DEND_B):
            fac[c] = DISTRIBUTION[c].get(part, 1.0)
        if part == "hcn" and morph.pyramidal:
            fac[DEND_B] = APICAL_HCN
        if part == "nav":
            fac[AIS] *= ais_nav
        out[part] = base * fac
    return out


class CompartmentCells:
    """Many isolated four-compartment cells, advanced together. Arrays are (n_cells, 4)."""

    def __init__(self, profiles: list, morphs: list, ais_nav=None):
        n = self.n = len(profiles)
        ais_nav = np.ones(n) if ais_nav is None else np.asarray(ais_nav, float)
        dens = [densities(p, m, a) for p, m, a in zip(profiles, morphs, ais_nav)]
        self.g = {k: np.array([d[k] for d in dens]) for k in cm.PART_NAMES}
        self.area = np.array([m.area_cm2 for m in morphs])                 # cm2
        self.cap = self.area * 1e3                                          # nF (1 uF/cm2)
        self.gc = np.array([m.coupling_uS for m in morphs])                 # uS to parent
        self.parent = np.array([m.parent for m in morphs])
        self.vt = np.array([p.vt for p in profiles])[:, None]
        self.vt_k = np.array([p.vt if p.vt_k is None else p.vt_k for p in profiles])[:, None]
        self.kin = np.array([p.kin for p in profiles])[:, None]
        shape = (n, N_COMP)
        self.v = np.full(shape, -70.0)
        self.m_h, self.n_k, self.n_3 = np.full(shape, 0.9), np.full(shape, 0.02), np.full(shape, 0.01)
        self.p_m, self.q_h = np.full(shape, 0.05), np.full(shape, 0.1)
        self.a_d, self.b_d, self.m_bk = np.full(shape, 0.1), np.full(shape, 0.9), np.zeros(shape)
        self.ca = np.full(shape, 5e-5)
        self.refractory = np.zeros(n)
        rows = np.arange(n)
        # sum of child couplings per compartment (for the diagonal)
        self.child_g = np.zeros(shape)
        for j in range(1, N_COMP):
            np.add.at(self.child_g, (rows, self.parent[:, j]), self.gc[:, j])
        self._rows = rows

    def step(self, dt: float, i_soma_nA: np.ndarray) -> np.ndarray:
        """Advance dt ms with ``i_soma_nA`` injected into the soma; returns somatic spikes."""
        v, g = self.v, self.g
        u = v - self.vt
        uk = v - self.vt_k
        # Nav / Kdr (Pospischil 2008), Kdr with its own offset
        a_m = 0.32 * cm._vtrap(-(u - 13.0), 4.0)
        b_m = 0.28 * cm._vtrap(u - 40.0, 5.0)
        m_inf = a_m / (a_m + b_m)
        a_h = 0.128 * np.exp(-(u - 17.0) / 18.0)
        b_h = 4.0 / (1.0 + np.exp(-(u - 40.0) / 5.0))
        a_n = 0.032 * cm._vtrap(-(uk - 15.0), 5.0)
        b_n = 0.5 * np.exp(-(uk - 10.0) / 40.0)
        h_inf, tau_h = a_h / (a_h + b_h), 1.0 / ((a_h + b_h) * self.kin)
        n_inf, tau_n = a_n / (a_n + b_n), 1.0 / ((a_n + b_n) * self.kin)
        self.m_h = h_inf + (self.m_h - h_inf) * np.exp(-dt / tau_h)
        self.n_k = n_inf + (self.n_k - n_inf) * np.exp(-dt / tau_n)
        n3_inf = 1.0 / (1.0 + np.exp(-(v + 5.0) / 9.0))
        tau_3 = 0.3 + 1.5 / (1.0 + np.exp((v + 10.0) / 10.0))
        self.n_3 = n3_inf + (self.n_3 - n3_inf) * np.exp(-dt / tau_3)
        p_inf = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))
        tau_p = 600.0 / (3.3 * np.exp((v + 35.0) / 20.0) + np.exp(-(v + 35.0) / 20.0))
        self.p_m = p_inf + (self.p_m - p_inf) * np.exp(-dt / tau_p)
        q_inf = 1.0 / (1.0 + np.exp((v + 82.0) / 7.0))
        tau_q = 40.0 + 100.0 / (np.exp((v + 75.0) / 15.0) + np.exp(-(v + 75.0) / 15.0))
        self.q_h = q_inf + (self.q_h - q_inf) * np.exp(-dt / tau_q)
        mca = 1.0 / (1.0 + np.exp(-(v + 20.0) / 9.0))
        g_ca = g["cav"] * mca * mca
        sk_open = self.ca ** 2 / (self.ca ** 2 + 4e-4 ** 2)
        a_inf = 1.0 / (1.0 + np.exp(-(v + 50.0) / 20.0))
        b_inf = 1.0 / (1.0 + np.exp((v + 70.0) / 6.0))
        self.a_d = a_inf + (self.a_d - a_inf) * np.exp(-dt / 2.0)
        self.b_d = b_inf + (self.b_d - b_inf) * np.exp(-dt / 150.0)
        ca_nano = self.ca + 2e-3 * (g["cav"] / cm.PARTS["cav"][1]) * mca * mca
        v_half = 30.0 - 40.0 * np.log10(ca_nano / 4e-4)
        bk_inf = 1.0 / (1.0 + np.exp(-(v - v_half) / 12.0))
        self.m_bk = bk_inf + (self.m_bk - bk_inf) * np.exp(-dt / 1.0)
        kir2_open = 1.0 / (1.0 + np.exp((v - E_K - 10.0) / 6.0))
        kir41_open = 1.0 / (1.0 + np.exp((v - E_K - 40.0) / 25.0))

        gK = (g["kdr"] * self.n_k ** 4 + g["kv3"] * self.n_3 ** 2 + g["km"] * self.p_m
              + g["sk"] * sk_open + g["kir2"] * kir2_open + g["kir41"] * kir41_open + g["k2p"]
              + g["kv1"] * self.a_d ** 3 * self.b_d + g["bk"] * self.m_bk)
        gNa = g["nav"] * m_inf ** 3 * self.m_h + g["nalcn"]
        g_hcn = g["hcn"] * self.q_h
        f_na_h = 0.44
        i_pump = g["pump"] * PUMP_REST
        g_tot = gK + gNa + g_hcn + g_ca + g["clleak"]                         # mS/cm2
        drive = (gK * E_K + gNa * E_NA + g_hcn * (f_na_h * E_NA + (1 - f_na_h) * E_K)
                 + g_ca * cm.E_CA + g["clleak"] * cm.E_CL - i_pump)            # uA/cm2
        # absolute units: uS, nA, nF
        G = g_tot * self.area * 1e3
        b = self.cap / dt * v + drive * self.area * 1e3
        b[:, SOMA] += i_soma_nA
        d = self.cap / dt + G + self.child_g
        d[:, 1:] += self.gc[:, 1:]
        # Hines elimination: leaves into parents (3, 2, 1 keeps children before parents), then back
        rows = self._rows
        for j in (3, 2, 1):
            par = self.parent[:, j]
            f = self.gc[:, j] / d[:, j]
            d[rows, par] -= self.gc[:, j] * f
            b[rows, par] += f * b[:, j]
        v_new = np.empty_like(v)
        v_new[:, SOMA] = b[:, SOMA] / d[:, SOMA]
        for j in (1, 2, 3):
            v_new[:, j] = (b[:, j] + self.gc[:, j] * v_new[rows, self.parent[:, j]]) / d[:, j]

        i_ca = g_ca * (v_new - cm.E_CA)
        self.ca = np.maximum(1e-6, self.ca + dt * (-2e-5 * i_ca - (self.ca - 5e-5) / 80.0))
        self.refractory = np.maximum(0.0, self.refractory - dt)
        spiked = (v_new[:, SOMA] > 0.0) & (v[:, SOMA] <= 0.0) & (self.refractory <= 0.0)
        self.refractory[spiked] = 1.0
        self.v = v_new
        return spiked


def ephys_batch(cells: list, *, dt: float = 0.025, settle_ms: float = 1000.0, step_ms: float = 600.0,
                record_ais: bool = False) -> list[dict]:
    """The step protocol of ``cell_model.ephys_batch`` for four-compartment cells, recorded at
    the soma. ``cells`` is a list of (profile, morphology, ais_nav factor)."""
    steps = cm.STEPS_PA
    n_s = len(steps)
    profs = [p for p, _, _ in cells for _ in range(n_s)]
    morphs = [m for _, m, _ in cells for _ in range(n_s)]
    ais = [a for _, _, a in cells for _ in range(n_s)]
    sim = CompartmentCells(profs, morphs, ais)
    zero = np.zeros(sim.n)
    for _ in range(int(settle_ms / dt)):
        sim.step(dt, zero)
    rest = sim.v[:, SOMA].copy()
    i_nA = np.tile(steps, len(cells)) * 1e-3
    n_t = int(step_ms / dt)
    trace = np.empty((n_t, sim.n), dtype=np.float32)
    ais_trace = np.empty((n_t, sim.n), dtype=np.float32) if record_ais else None
    spikes = [[] for _ in range(sim.n)]
    for k in range(n_t):
        s = sim.step(dt, i_nA)
        trace[k] = sim.v[:, SOMA]
        if record_ais:
            ais_trace[k] = sim.v[:, AIS]
        for j in np.flatnonzero(s):
            spikes[j].append(k * dt)
    out = []
    for c, (prof, _, _) in enumerate(cells):
        o = slice(c * n_s, (c + 1) * n_s)
        feat = cm.measure_steps(prof.name, trace[:, o], rest[o], spikes[o], dt, step_ms)
        if record_ais:
            feat["_traces"] = (trace[:, o], ais_trace[:, o])
        out.append(feat)
    return out

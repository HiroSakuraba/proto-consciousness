"""Semi-quantitative mitochondrial bioenergetics for the model organism.

Each cell holds a network of mitochondrial pools. A pool is a stretch of
network with uniform contents: protein mass, mutant mtDNA fraction (h),
oxidative damage to the respiratory chain (d), matrix Ca2+, a PINK1 tag and a
permeability-transition flag. The fast physics is solved to quasi-steady state
every tick, in real units:

  supply   a = VS * G/(G+KG) * (1 + Ca boost) * m          nmol O2/min
  chain    b = VE * cap(h, d) * g(psi) * m                  nmol O2/min
  OCR      J = a*b/(a+b),   NADH reduced fraction n = a/(a+b)
  protons  pumped = 20 H+/O2 * J                            (10 H+ per NADH)
           leak   = L0 * m * exp((psi - 150 mV)/kL)        (non-ohmic)
           ATP synthase uses 4 H+ per cytosolic ATP and runs in reverse,
           burning ATP, once psi falls below its reversal potential. IF1
           limits the reverse rate.

psi is found by bisection on the proton balance. ATP is shared between
essential and optional demand; glycolysis (2 ATP per glucose) is a small
backup. ROS rises steeply with psi (reverse electron transport) and with a
highly reduced NADH pool (forward leak from complex I).

Slow processes run in hours: matrix Ca2+ uptake (driven by psi), ROS damage,
the permeability transition (Ca2+ x ROS, raised threshold without
cyclophilin D), PINK1 tagging of depolarized pools, Parkin mitophagy of small
tagged fragments, fission with uneven segregation of damage, fusion of
polarized pools only (OPA1 needs membrane potential), and PGC-1a-driven
biogenesis whose drive integrates the energy (AMPK) and ROS signals.

Calibration targets and their sources are listed in CALIBRATION. Fitted
values come from scripts/calibrate_bioenergetics.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import exp, log

import numpy as np

# ---------------------------------------------------------------------------
# Stoichiometry (textbook values)
# ---------------------------------------------------------------------------
H_PER_O2 = 20.0  # 10 H+ per NADH-linked O atom; P/O = 10/4 = 2.5
H_PER_ATP = 4.0  # 8.33 c-ring + Pi/ADP transport, rounded as in the P/O 2.5 convention
O2_PER_GLUCOSE = 6.0
SUBSTRATE_ATP_PER_GLUCOSE = 4.0  # 2 glycolytic + 2 GTP for a fully oxidized glucose
GLYCOLYTIC_ATP_PER_GLUCOSE = 2.0
PSI_MAX = 240.0

CALIBRATION = {
    "resting_psi_mV": (139.0, "Gerencser et al. 2012, cultured rat cortical neurons, -139 mV at rest"),
    "psi_range_mV": ((108.0, 158.0), "Gerencser et al. 2012, regulated range with demand and Ca2+"),
    "leak_fraction_basal": (0.20, "Rolfe & Brown 1997, ~20% of mitochondrial respiration uncoupled by leak"),
    "isolated_state3_ocr": (42.3, "NMRI mouse brain mitochondria, malate+glutamate, nmol O2/min/mg"),
    "isolated_state4_ocr": (6.9, "same table, state 4"),
    "spare_capacity_ratio": (2.0, "assumed: FCCP maximum about twice basal in cultured neurons"),
    "heteroplasmy_threshold": ((0.60, 0.90), "biochemical threshold of 60-90% mutant mtDNA"),
    "ros_10mV_drop": (0.30, "ROS falls ~70% for a 10 mV depolarization near state 4 (Korshunov 1997 lineage)"),
    "turnover_half_life_days": (25.7, "median half-life of striatal synaptic mitochondrial proteins"),
}


@dataclass(frozen=True)
class Params:
    """Fitted and assumed physiology. Rates are per mg mitochondrial protein."""

    ve: float = 100.0  # chain Vmax, nmol O2/min/mg
    vs: float = 3000.0  # dehydrogenase supply Vmax, nmol O2/min/mg
    psi_stall: float = 117.1866  # chain back-pressure midpoint, mV
    k_etc: float = 23.3177
    leak0: float = 78.8394  # leak at 150 mV, nmol H+/min/mg
    k_leak: float = 40.0
    vsyn: float = 574.1168  # synthase Vmax, nmol ATP/min/mg
    psi_rev: float = 95.0  # reversal potential of ATP synthase, mV (assumed)
    k_syn: float = 80.0
    if1_reverse: float = 0.20  # reverse rate retained with IF1 present
    glycolysis_vmax: float = 9.0  # nmol glucose/min/mg to lactate (neurons: small reserve)
    glyco_phi: float = 118.0  # glycolysis is inhibited as ATP/ADP (phi) rises (PFK feedback)
    glyco_k: float = 6.0
    h50: float = 0.80
    h_width: float = 0.035
    # Only 2 of the synthase's subunits are mtDNA-encoded (7 for complex I), so it tolerates more.
    h50_synthase: float = 0.95
    ros_psi: float = 160.0
    k_ros: float = 8.3  # exp(-10/8.3) = 0.30
    ros_reduced: float = 0.6
    calcium_boost: float = 0.6  # maximal stimulation of dehydrogenases by matrix Ca2+
    psi_fuse: float = 100.0  # absolute floor: OPA1 is cleaved in strongly depolarized membranes
    fuse_margin: float = 8.0  # mV below the cell mean where fusion becomes unlikely (assumed)
    fuse_width: float = 2.0
    fragment_floor: float = 0.01
    psi_pink: float = 105.0  # PINK1 is stabilized just below the lowest physiological psi (108 mV; assumed)
    # Slow rates per hour.
    ca_uptake: float = 1.4
    ca_efflux: float = 0.45
    ptp_threshold: float = 1.0
    ptp_threshold_no_cypd: float = 2.2
    # Basal turnover then holds steady-state damage near 5%: d* = k/(k + turnover).
    ros_damage: float = 6.0e-5
    tag_on: float = 0.5  # PINK1 accumulation per hour on a depolarized fragment
    tag_off: float = 0.6
    tag_width: float = 3.0  # mV; PINK1 is imported and degraded in polarized mitochondria
    tag_floor: float = 0.05  # Parkin needs a minimum of phospho-ubiquitin before engulfment
    mitophagy: float = 0.10  # per hour for a fully tagged small fragment
    independent_mitophagy: float = 0.004  # receptor-mediated, Parkin-independent
    mitophagy_capacity: float = 0.008  # lysosomal throughput: selective removal per hour, fraction of mass
    turnover: float = log(2) / (25.7 * 24)
    biogenesis_tau_h: float = 48.0
    pgc_min: float = 0.25
    pgc_max: float = 3.0  # biogenesis tops out near three times basal turnover
    load_drive: float = 2.0  # PGC-1a gain on oxphos load fraction (AMPK rises as ATP/ADP falls)
    deficit_drive: float = 2.0  # extra gain once ATP demand goes unmet
    ros_drive: float = 0.25  # hormetic ROS signal above ros_floor
    ros_floor: float = 1.5
    ros_harm: float = 4.0  # above this relative ROS per mass, PGC-1a drive is suppressed
    memory_learn: float = 0.002  # stress-history priming per hour at full strain (hypothesis)
    memory_tau_h: float = 60 * 24.0
    memory_gain: float = 1.0  # primed cells defend a lower load fraction, i.e. more reserve
    fission_unit: float = 0.06  # smallest fragment, as a fraction of reference cell mass
    segregation: float = 0.45
    biogenesis_glucose: float = 900.0  # nmol glucose per mg protein built
    recycle_yield: float = 0.5
    basal_demand: float = 87.9066  # nmol ATP/min/mg, reference resting demand
    glucose_normal: float = 10.0  # nmol glucose/min/mg delivered at rest, ~3x resting use
    k_glucose: float = 4.0  # half-saturation of mitochondrial substrate supply
    ca_base: float = 0.10
    ca_deficit: float = 1.0  # an essential-ATP deficit near 50% sustained for hours overloads Ca2+



PARAMS = Params()


@dataclass(frozen=True)
class Genotype:
    fusion: bool = True  # Mfn1/2 and OPA1
    fission: bool = True  # Drp1
    parkin: bool = True
    if1: bool = True
    cypd: bool = True
    selective_fusion: bool = True  # False: depolarized pools also fuse (no quality gate)


WILD_TYPE = Genotype()


@dataclass(frozen=True)
class Drugs:
    oligomycin: bool = False
    uncoupler: float = 0.0  # added protonophore conductance, nmol H+/min/mg/mV
    chain_block: float = 0.0  # 0..1, rotenone/antimycin
    calcium: float = 0.0  # added cytosolic Ca2+ load


NO_DRUGS = Drugs()


def threshold_capacity(h: np.ndarray, p: Params = PARAMS, h50: float | None = None) -> np.ndarray:
    """Respiratory capacity left at mutant fraction h (biochemical threshold)."""
    mid = p.h50 if h50 is None else h50
    raw = 1.0 / (1.0 + np.exp((h - mid) / p.h_width))
    return raw / (1.0 / (1.0 + exp(-mid / p.h_width)))


@dataclass
class Network:
    mass: np.ndarray
    h: np.ndarray
    d: np.ndarray
    ca: np.ndarray
    tag: np.ndarray
    ptp: np.ndarray

    @classmethod
    def make(cls, pools: int = 1, mass: float = 1.0, h=0.0, d=0.0) -> Network:
        if pools == 0:
            z = np.zeros(0)
            return cls(z, z.copy(), z.copy(), z.copy(), z.copy(), np.zeros(0, dtype=bool))
        hs = np.broadcast_to(np.asarray(h, dtype=float), (pools,)).copy()
        ds = np.broadcast_to(np.asarray(d, dtype=float), (pools,)).copy()
        return cls(np.full(pools, mass / pools), hs, ds, np.zeros(pools), np.zeros(pools),
                   np.zeros(pools, dtype=bool))

    def copy(self) -> Network:
        return Network(*(a.copy() for a in (self.mass, self.h, self.d, self.ca, self.tag, self.ptp)))

    @property
    def total(self) -> float:
        return float(self.mass.sum())

    def mean(self, attr: str) -> float:
        total = self.mass.sum()
        return float((getattr(self, attr) * self.mass).sum() / total) if total > 0 else 0.0

    def keep(self, mask: np.ndarray) -> None:
        for name in ("mass", "h", "d", "ca", "tag", "ptp"):
            setattr(self, name, getattr(self, name)[mask])

    def append(self, mass, h, d, ca=0.0, tag=0.0, ptp=False) -> None:
        self.mass = np.append(self.mass, mass)
        self.h = np.append(self.h, h)
        self.d = np.append(self.d, d)
        self.ca = np.append(self.ca, ca)
        self.tag = np.append(self.tag, tag)
        self.ptp = np.append(self.ptp, ptp)


# ---------------------------------------------------------------------------
# Fast physics
# ---------------------------------------------------------------------------

def _bisect(fn, shape, iters: int = 32) -> np.ndarray:
    lo = np.zeros(shape)
    hi = np.full(shape, PSI_MAX)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        positive = fn(mid) > 0.0
        lo = np.where(positive, mid, lo)
        hi = np.where(positive, hi, mid)
    return 0.5 * (lo + hi)


@dataclass
class Terms:
    """Per-pool coefficients for one solve."""

    a: np.ndarray  # supply conductance, nmol O2/min
    ve_cap: np.ndarray  # chain capacity x mass
    leak_scale: np.ndarray
    syn_scale: np.ndarray
    reverse: np.ndarray  # fraction of synthase Vmax available in reverse
    uncoupler: np.ndarray
    p: Params
    glyco_max: float = 0.0  # glycolytic ATP at full activation, nmol/min
    glucose: float = 0.0  # delivered glucose, shared by oxidation and glycolysis, nmol/min

    def _chain(self, psi: np.ndarray) -> np.ndarray:
        return self.ve_cap / (1.0 + np.exp((psi - self.p.psi_stall) / self.p.k_etc))

    def flux(self, psi: np.ndarray) -> np.ndarray:
        b = self._chain(psi)
        total = self.a + b
        return np.where(total > 0, self.a * b / np.maximum(total, 1e-300), 0.0)

    def nadh(self, psi: np.ndarray) -> np.ndarray:
        b = self._chain(psi)
        total = self.a + b
        return np.where(total > 0, self.a / np.maximum(total, 1e-300), 1.0)

    def leak(self, psi: np.ndarray) -> np.ndarray:
        return self.leak_scale * np.exp((psi - 150.0) / self.p.k_leak) + self.uncoupler * psi

    def synthase(self, psi: np.ndarray, phi) -> np.ndarray:
        """ATP made (negative: hydrolysed) against the cytosolic phosphorylation potential phi (mV)."""
        drive = np.tanh((psi - phi) / self.p.k_syn)
        return self.syn_scale * np.where(drive >= 0, drive, self.reverse * drive)

    def surplus(self, psi: np.ndarray, phi) -> np.ndarray:
        return H_PER_O2 * self.flux(psi) - self.leak(psi) - H_PER_ATP * self.synthase(psi, phi)

    def psi_at(self, phi: np.ndarray) -> np.ndarray:
        phi = np.asarray(phi, dtype=float)[:, None]
        return _bisect(lambda x: self.surplus(x, phi), (phi.shape[0], self.a.shape[0]))

    def total_atp(self, psi: np.ndarray, phi: np.ndarray) -> np.ndarray:
        phi = np.asarray(phi, dtype=float)
        oxidized = self.flux(psi) / O2_PER_GLUCOSE
        mito = (self.synthase(psi, phi[:, None]) + SUBSTRATE_ATP_PER_GLUCOSE * oxidized).sum(axis=1)
        return mito + self.glycolysis(phi, oxidized.sum(axis=1))

    def glycolysis(self, phi, oxidized=0.0) -> np.ndarray:
        """Glycolytic ATP at phi, limited to the glucose that oxidation leaves over."""
        rate = self.glyco_max / (1.0 + np.exp((np.asarray(phi, dtype=float) - self.p.glyco_phi) / self.p.glyco_k))
        left = np.maximum(self.glucose - np.asarray(oxidized, dtype=float), 0.0)
        return np.minimum(rate, GLYCOLYTIC_ATP_PER_GLUCOSE * left)


def make_terms(net: Network, glucose: float, genotype: Genotype, drugs: Drugs, p: Params) -> Terms:
    m = net.mass
    sigma = glucose / (glucose + p.k_glucose) if glucose > 0 else 0.0
    boost = 1.0 + p.calcium_boost * net.ca / (net.ca + 0.5)
    cap = threshold_capacity(net.h, p) * (1.0 - net.d) * (1.0 - drugs.chain_block)
    cap = np.where(net.ptp, 0.05 * cap, cap)  # cytochrome c is lost after the transition
    leak_scale = p.leak0 * m * np.where(net.ptp, 400.0, 1.0)
    syn_scale = np.zeros_like(m) if drugs.oligomycin else p.vsyn * m * threshold_capacity(net.h, p, p.h50_synthase)
    reverse = np.full_like(m, p.if1_reverse if genotype.if1 else 1.0)
    supply = p.vs * sigma * boost * m
    total = supply.sum()
    if total > O2_PER_GLUCOSE * glucose:  # oxidation can never use more glucose than arrives
        supply = supply * (O2_PER_GLUCOSE * glucose / total)
    glyco_max = GLYCOLYTIC_ATP_PER_GLUCOSE * min(p.glycolysis_vmax, glucose)
    return Terms(supply, p.ve * cap * m, leak_scale, syn_scale, reverse,
                 drugs.uncoupler * m, p, glyco_max, glucose)


@dataclass
class Solve:
    psi: np.ndarray
    ocr: np.ndarray  # nmol O2/min
    nadh: np.ndarray
    atp: np.ndarray  # synthase output per pool, negative in reverse
    leak: np.ndarray
    ros: np.ndarray  # relative units
    phi: float  # cytosolic phosphorylation potential, mV
    mito_atp: float  # net ATP from mitochondria incl. substrate-level, nmol/min
    glyco_atp: float  # glycolytic ATP at phi, nmol/min
    capacity: float  # mitochondria + glycolysis at ADP saturation (phi = psi_rev)
    mito_capacity: float


_COARSE = 13
_FINE = 7


def solve_network(net: Network, glucose: float, demand: float, genotype: Genotype = WILD_TYPE,
                  drugs: Drugs = NO_DRUGS, p: Params = PARAMS) -> Solve:
    """Quasi-steady state at which mitochondria plus glycolysis supply `demand` (nmol ATP/min).

    All pools share one cytosolic phosphorylation potential phi. Pools with a weak chain sit at a
    lower psi, and below phi their synthase runs in reverse. Glycolysis is inhibited as phi rises.
    If demand exceeds supply at ADP saturation, phi stays at psi_rev and the cell is in deficit.
    """
    n = len(net.mass)
    if n == 0:
        z = np.zeros(0)
        return Solve(z, z, z, z, z, z, PSI_MAX, 0.0, 0.0, 0.0, 0.0)
    t = make_terms(net, glucose, genotype, drugs, p)
    grid = np.linspace(p.psi_rev, PSI_MAX, _COARSE)
    grid_psi = t.psi_at(grid)
    total = t.total_atp(grid_psi, grid)
    capacity = float(total[0])
    glyco_at_capacity = float(t.glycolysis(grid[0], t.flux(grid_psi[0]).sum() / O2_PER_GLUCOSE))
    if demand >= capacity:
        phi = float(grid[0])
    else:
        k = int(np.nonzero(total >= demand)[0].max())
        if k >= _COARSE - 1:
            phi = float(grid[-1])
        else:
            fine = np.linspace(grid[k], grid[k + 1], _FINE)
            ftotal = t.total_atp(t.psi_at(fine), fine)
            j = min(int(np.nonzero(ftotal >= demand)[0].max()), _FINE - 2)
            a, b = float(fine[j]), float(fine[j + 1])
            fa, fb = float(ftotal[j]) - demand, float(ftotal[j + 1]) - demand
            phi = a
            # Regula falsi with the Illinois fix: supply must match demand to ~1e-12.
            side = 0
            for _ in range(30):
                phi = b - fb * (b - a) / (fb - fa) if fb != fa else 0.5 * (a + b)
                fp = float(t.total_atp(t.psi_at(np.array([phi])), np.array([phi]))[0]) - demand
                if abs(fp) < 1e-10 * max(1.0, demand):
                    break
                if (fp > 0) == (fa > 0):
                    a, fa = phi, fp
                    if side == -1:
                        fb *= 0.5
                    side = -1
                else:
                    b, fb = phi, fp
                    if side == 1:
                        fa *= 0.5
                    side = 1
    psi = t.psi_at(np.array([phi]))[0]
    nadh = t.nadh(psi)
    # Reverse electron transport at high psi plus forward leak from a highly reduced complex I.
    ros = net.mass * (nadh**2 * np.exp((psi - p.ros_psi) / p.k_ros) + p.ros_reduced * nadh**4)
    atp = t.synthase(psi, phi)
    flux = t.flux(psi)
    mito = float(atp.sum() + SUBSTRATE_ATP_PER_GLUCOSE * flux.sum() / O2_PER_GLUCOSE)
    glyco = float(t.glycolysis(phi, flux.sum() / O2_PER_GLUCOSE))
    return Solve(psi, flux, nadh, atp, t.leak(psi), ros / ROS_REFERENCE, phi, mito, glyco, capacity,
                 capacity - glyco_at_capacity)


ROS_REFERENCE = 1.0
LOAD_REFERENCE = 0.5


@dataclass
class TickResult:
    essential: float
    optional: float
    atp_oxphos: float
    atp_glycolysis: float
    atp_substrate: float
    glucose_oxidized: float
    glucose_glycolysed: float
    glucose_biogenesis: float
    glucose_unused: float
    ocr: float
    psi: float
    nadh: float
    ros: float
    ampk: float
    load_fraction: float
    atp_mito: float
    reverse_drain: float
    leak_fraction: float
    solve: Solve


# ---------------------------------------------------------------------------
# Cell
# ---------------------------------------------------------------------------

@dataclass
class MitoCell:
    net: Network
    genotype: Genotype = WILD_TYPE
    p: Params = PARAMS
    pgc: float = 1.0  # PGC-1a drive (slow memory of energy and ROS stress)
    memory: float = 0.0  # stress-history priming of the defended reserve (slowest variable)
    ca_cyto: float = PARAMS.ca_base
    dead: bool = False
    recycled: float = 0.0
    created: float = 0.0
    imported: float = 0.0
    degraded: float = 0.0
    _start: float = field(init=False)

    def __post_init__(self) -> None:
        self._start = self.net.total + self.recycled

    @classmethod
    def make(cls, pools: int = 1, mass: float = 1.0, h=0.0, d=0.0, genotype: Genotype = WILD_TYPE,
             p: Params = PARAMS) -> MitoCell:
        return cls(Network.make(pools, mass, h, d), genotype, p, ca_cyto=p.ca_base)

    def mass_error(self) -> float:
        return abs(self._start + self.created + self.imported
                   - self.net.total - self.recycled - self.degraded)

    def energetics(self, glucose: float, essential: float, optional: float = 0.0,
                   drugs: Drugs = NO_DRUGS) -> TickResult:
        """Serve ATP demand (nmol/min) from glucose delivery (nmol/min). No slow state changes."""
        p = self.p
        if self.dead:
            empty = solve_network(Network.make(0), 0.0, 0.0)
            return TickResult(0, 0, 0, 0, 0, 0, 0, 0, glucose, 0, 0, 0, 0, 1.0, 1.0, 0.0, 0, 0, empty)
        demand = essential + optional
        solve = solve_network(self.net, glucose, demand, self.genotype, drugs, p)
        synth = float(solve.atp[solve.atp > 0].sum())
        drain = float(-solve.atp[solve.atp < 0].sum())
        oxidized = float(solve.ocr.sum()) / O2_PER_GLUCOSE
        substrate_atp = SUBSTRATE_ATP_PER_GLUCOSE * oxidized
        mito = solve.mito_atp
        left = max(0.0, glucose - oxidized)
        glyco = min(solve.glyco_atp / GLYCOLYTIC_ATP_PER_GLUCOSE, left)
        glyco_atp = GLYCOLYTIC_ATP_PER_GLUCOSE * glyco
        available = max(0.0, mito + glyco_atp)
        served_e = min(essential, available)
        served_o = min(optional, available - served_e)
        ocr = float(solve.ocr.sum())
        leak_o2 = float(solve.leak.sum()) / H_PER_O2
        mass = self.net.mass
        weights = mass / mass.sum() if mass.sum() > 0 else mass
        deficit = 1.0 - (served_e + served_o) / demand if demand > 0 else 0.0
        load = max(0.0, mito) / solve.mito_capacity if solve.mito_capacity > 0 else 1.0
        return TickResult(served_e, served_o, synth, glyco_atp, substrate_atp, oxidized, glyco, 0.0,
                          left - glyco, ocr, float((solve.psi * weights).sum()),
                          float((solve.nadh * weights).sum()), float(solve.ros.sum()),
                          max(0.0, deficit), load, mito, drain,
                          leak_o2 / ocr if ocr > 0 else 0.0, solve)

    def step(self, glucose: float, essential: float, optional: float = 0.0, hours: float = 1.0,
             drugs: Drugs = NO_DRUGS) -> TickResult:
        """One tick: serve demand, then advance Ca2+, damage, quality control and biogenesis."""
        result = self.energetics(glucose, essential, optional, drugs)
        if self.dead:
            return result
        p, net, g = self.p, self.net, self.genotype
        solve = result.solve
        ess_deficit = 1.0 - result.essential / essential if essential > 0 else 0.0
        self.ca_cyto = p.ca_base + p.ca_deficit * ess_deficit**2 + drugs.calcium

        uptake = p.ca_uptake * self.ca_cyto / (1.0 + np.exp((90.0 - solve.psi) / 8.0))
        net.ca = net.ca + hours * (uptake - p.ca_efflux * net.ca)
        per_mass_ros = np.where(net.mass > 0, solve.ros / np.maximum(net.mass, 1e-12), 0.0)
        net.d = np.minimum(0.99, net.d + hours * p.ros_damage * per_mass_ros * (1.0 - net.d))
        limit = p.ptp_threshold if g.cypd else p.ptp_threshold_no_cypd
        sensitized = net.ca * (1.0 + 0.5 * np.maximum(per_mass_ros - 1.0, 0.0))
        net.ptp = net.ptp | (sensitized > limit)

        self._fission()
        # Polarization at the cell's actual load share, for tagging and the fusion gate.
        qc_psi = self._loaded_psi(glucose, result, drugs)
        pink = 1.0 / (1.0 + np.exp((qc_psi - p.psi_pink) / p.tag_width))
        net.tag = np.clip(net.tag + hours * (p.tag_on * pink - p.tag_off * net.tag * (1.0 - pink)), 0.0, 1.0)
        kept = self._mitophagy(hours)
        self._biogenesis(hours, result, glucose)
        self._fusion(qc_psi[kept])
        open_share = float(net.mass[net.ptp].sum() / net.mass.sum()) if net.mass.sum() > 0 else 1.0
        if open_share > 0.5 or net.total < 0.05:
            self.dead = True
        return result

    def _loaded_psi(self, glucose: float, result: TickResult, drugs: Drugs) -> np.ndarray:
        # Re-solve against the ATP the cell actually served. solve_network supplies that demand
        # from mitochondria plus glycolysis, so passing only the mitochondrial share would count
        # glycolysis twice and overstate psi.
        served = result.essential + result.optional
        return solve_network(self.net, glucose, served, self.genotype, drugs, self.p).psi

    def _fission(self) -> None:
        if not self.genotype.fission:
            return
        net, unit = self.net, self.p.fission_unit
        split = net.mass >= 2 * unit
        if not split.any():
            return
        s = self.p.segregation
        keep = ~split
        parts = [net.mass[keep], net.h[keep], net.d[keep], net.ca[keep], net.tag[keep], net.ptp[keep]]
        m, h, d = net.mass[split] / 2, net.h[split], net.d[split]
        sh, sd = s * np.minimum(h, 1 - h), s * np.minimum(d, 1 - d)
        for sign in (1.0, -1.0):
            parts[0] = np.append(parts[0], m)
            parts[1] = np.append(parts[1], h + sign * sh)
            parts[2] = np.append(parts[2], d + sign * sd)
            parts[3] = np.append(parts[3], net.ca[split])
            parts[4] = np.append(parts[4], net.tag[split])
            parts[5] = np.append(parts[5], net.ptp[split])
        net.mass, net.h, net.d, net.ca, net.tag, net.ptp = parts

    def _mitophagy(self, hours: float) -> np.ndarray:
        net, p = self.net, self.p
        selective = (p.mitophagy if self.genotype.parkin else 0.0) + p.independent_mitophagy
        size_gate = np.minimum(1.0, 2 * p.fission_unit / np.maximum(net.mass, 1e-12))
        marked = np.maximum(net.tag - p.tag_floor, 0.0) / (1.0 - p.tag_floor)
        chosen = net.mass * (1.0 - np.exp(-(selective * marked * size_gate + np.where(net.ptp, 0.2, 0.0)) * hours))
        limit = p.mitophagy_capacity * hours * net.total
        if chosen.sum() > limit:
            chosen *= limit / chosen.sum()
        removed = chosen + (net.mass - chosen) * (1.0 - exp(-p.turnover * hours))
        net.mass = net.mass - removed
        total = float(removed.sum())
        self.recycled += p.recycle_yield * total
        self.degraded += (1.0 - p.recycle_yield) * total
        kept = net.mass > 1e-6
        self.degraded += float(net.mass[~kept].sum())
        net.keep(kept)
        return kept

    def _biogenesis(self, hours: float, result: TickResult, glucose: float) -> None:
        p, net = self.p, self.net
        per_mass = result.ros / max(net.total, 1e-9)
        # Stress history integrates how close the cell runs to its capacity, deficits included.
        strain = max(0.0, result.load_fraction - LOAD_REFERENCE) / (1.0 - LOAD_REFERENCE) + result.ampk
        self.memory += hours * (p.memory_learn * strain - self.memory / p.memory_tau_h)
        defended = LOAD_REFERENCE / (1.0 + p.memory_gain * self.memory)
        target = (1.0 + p.load_drive * (result.load_fraction - defended) / defended
                  + p.deficit_drive * result.ampk
                  + p.ros_drive * max(0.0, min(per_mass, p.ros_harm) - p.ros_floor)
                  - 0.5 * max(0.0, per_mass - p.ros_harm))
        target = min(p.pgc_max, max(p.pgc_min, target))
        self.pgc += (target - self.pgc) * (1.0 - exp(-hours / p.biogenesis_tau_h))
        polarized = ~net.ptp & (net.tag < 0.5)
        if not polarized.any():
            return
        # Biogenesis replaces basal turnover at pgc = 1 and needs spare ATP to build protein.
        energy_ok = min(1.0, max(0.0, 2.0 * (1.0 - result.ampk)))  # building stalls only in deep deficit
        build = p.turnover * self.pgc * net.total * hours * energy_ok
        from_recycled = min(build, self.recycled)
        fuel_needed = (build - from_recycled) * p.biogenesis_glucose
        affordable = result.glucose_unused * 60.0 * hours
        if fuel_needed > affordable:
            build = from_recycled + affordable / p.biogenesis_glucose
            fuel_needed = affordable
        if build <= 0:
            return
        self.recycled -= from_recycled
        self.created += build - from_recycled
        result.glucose_biogenesis = fuel_needed / (60.0 * hours)
        result.glucose_unused -= result.glucose_biogenesis
        # New protein joins polarized pools in proportion to their mass and inherits their mtDNA.
        w = np.where(polarized, net.mass, 0.0)
        add = build * w / w.sum()
        new_mass = net.mass + add
        net.d = np.where(new_mass > 0, net.d * net.mass / np.maximum(new_mass, 1e-12), net.d)
        net.mass = new_mass

    def _fusion(self, psi: np.ndarray) -> None:
        """Fragments rejoin the network in proportion to their polarization (Twig et al. 2008).

        The fused share of a fragment falls off smoothly once it sits more than fuse_margin below
        the cell's mass-weighted potential, and vanishes below the absolute floor psi_fuse.
        The unfused remainder stays a separate fragment with the same contents.
        """
        g, net, p = self.genotype, self.net, self.p
        if not g.fusion or len(net.mass) < 2:
            return
        open_pore = net.ptp
        if g.selective_fusion:
            alive = ~open_pore
            mean_psi = float((psi[alive] * net.mass[alive]).sum() / net.mass[alive].sum()) if alive.any() else 0.0
            share = 1.0 / (1.0 + np.exp(-(psi - (mean_psi - p.fuse_margin)) / p.fuse_width))
            share *= 1.0 / (1.0 + np.exp(-(psi - p.psi_fuse) / p.fuse_width))
        else:
            share = np.ones_like(net.mass)
        share = np.where(open_pore, 0.0, share)
        joined = share * net.mass
        rest = net.mass - joined
        # Remainders too small to track are folded into the network with the joined material.
        tiny = (rest < p.fragment_floor) & ~open_pore
        joined = np.where(tiny, net.mass, joined)
        rest = np.where(tiny, 0.0, rest)
        total = joined.sum()
        if total <= 0 or (joined > 0).sum() < 2 and not tiny.any():
            return
        merged = [total] + [float((getattr(net, a) * joined).sum() / total) for a in ("h", "d", "ca", "tag")]
        net.mass = rest
        net.keep(rest > 0)
        net.append(*merged, ptp=False)

    def import_mitochondria(self, mass: float, h: float = 0.0, d: float = 0.0) -> None:
        """Healthy organelles delivered from outside the cell (glial transfer, donor depot)."""
        self.net.append(mass, h, d)
        self.imported += mass


def reference_cell(**kwargs) -> MitoCell:
    return MitoCell.make(**kwargs)


def _set_references() -> None:
    """Relative ROS and the defended load fraction are anchored to the resting reference cell."""
    global ROS_REFERENCE, LOAD_REFERENCE
    cell = MitoCell.make()
    ROS_REFERENCE = 1.0
    raw = cell.energetics(PARAMS.glucose_normal, PARAMS.basal_demand)
    ROS_REFERENCE = raw.ros
    LOAD_REFERENCE = raw.load_fraction


_set_references()


FCCP_DOSES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)


def stress_test(cell: MitoCell, glucose: float | None = None, demand: float | None = None) -> dict:
    """Simulated Seahorse mito stress test on a copy of the cell: basal, oligomycin, FCCP, rot/AA."""
    p = cell.p
    glucose = p.glucose_normal if glucose is None else glucose
    demand = p.basal_demand if demand is None else demand
    probe = MitoCell(cell.net.copy(), cell.genotype, p, cell.pgc, cell.memory, cell.ca_cyto, cell.dead)
    basal = probe.energetics(glucose, demand)
    oligo = probe.energetics(glucose, demand, drugs=Drugs(oligomycin=True))
    # FCCP is titrated and the peak OCR is reported, as in the assay.
    fccp_run = max((probe.energetics(glucose, demand, drugs=Drugs(oligomycin=True, uncoupler=dose))
                    for dose in FCCP_DOSES), key=lambda r: r.ocr)
    rot = probe.energetics(glucose, demand, drugs=Drugs(oligomycin=True, chain_block=1.0))
    return {"basal": basal.ocr, "oligomycin": oligo.ocr, "maximal": fccp_run.ocr, "rotenone": rot.ocr,
            "atp_linked": basal.ocr - oligo.ocr, "leak": oligo.ocr,
            "spare": fccp_run.ocr - basal.ocr,
            "coupling_efficiency": (basal.ocr - oligo.ocr) / basal.ocr if basal.ocr else 0.0,
            "psi_basal": basal.psi, "psi_oligomycin": oligo.psi, "psi_fccp": fccp_run.psi,
            "nadh_basal": basal.nadh, "nadh_fccp": fccp_run.nadh, "nadh_rotenone": rot.nadh}


def with_params(**changes) -> Params:
    return replace(PARAMS, **changes)

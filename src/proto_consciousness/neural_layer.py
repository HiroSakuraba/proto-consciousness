"""Excitable neuron-like layer coupled to a somatic/glial bioelectric layer.

Contrasts directly with the bistable somatic sheet (`bioelectric.py`):
- Neurons use a fast voltage-gated Na+ upstroke + delayed-rectifier K+ recovery gate
  (Morris-Lecar / Hodgkin-Huxley-lite dynamics) so action potentials spike above +15 mV
  and reset below -65 mV instead of latching depolarized.
- Wiring follows Dale's law: ~80% excitatory (AMPA-like, E_syn = 0 mV, tau = 5 ms) and
  ~20% inhibitory (GABA-like, E_syn = -80 mV, tau = 12 ms) on a sparse directed graph,
  producing fast E/I rhythms (beta/gamma band).
- A somatic/glial layer (`BioelectricTissue` with `BIO_SOMATIC` + `TissueEnergetics`)
  sits underneath the neural layer, managing:
  1. Extracellular K+ spatial buffering (`k_ext`) through glial gap junctions, which
     sets the overlying neurons' K+ reversal potential E_K.
  2. Conserved astrocyte-neuron lactate/fuel shuttling (exact fuel ledger conservation,
     `max_ledger_error < 1e-12`) across plastic glial gap junctions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

from . import bioelectric as be
from . import bioelectric_study as bs
from .bioenergetic_tissue import TissueEnergetics


@dataclass(frozen=True)
class NeuralParams:
    e_na: float = 55.0       # mV, sodium reversal potential
    e_k: float = -85.0       # mV, baseline potassium reversal potential
    e_leak: float = -65.0    # mV, leak reversal potential
    g_na: float = 5.0        # mS/cm^2, fast voltage-gated Na+ conductance
    g_k: float = 8.0         # mS/cm^2, delayed-rectifier K+ conductance
    g_leak: float = 0.45     # mS/cm^2, passive leak conductance
    v_na: float = -20.0      # mV, Na+ activation midpoint
    k_na: float = 8.5        # mV, Na+ activation slope
    v_n: float = -24.0       # mV, K+ recovery gate midpoint
    k_n: float = 7.5         # mV, K+ recovery gate slope
    tau_n_ms: float = 7.5    # ms, K+ recovery time scale
    pump_mv_ms: float = 4.5  # mV/ms, electrogenic Na/K pump hyperpolarizing drive at full ATP
    e_exc: float = 0.0       # mV, excitatory (AMPA) reversal potential
    e_inh: float = -80.0     # mV, inhibitory (GABA) reversal potential
    tau_exc_ms: float = 5.0  # ms, excitatory synaptic decay
    tau_inh_ms: float = 12.0 # ms, inhibitory synaptic decay
    g_exc: float = 0.38      # excitatory synaptic conductance scale
    g_inh: float = 0.90      # inhibitory synaptic conductance scale
    spike_k_release: float = 0.012  # extracellular K+ load added per spike to underlying glia
    spike_fuel_cost: float = 0.004 # fuel units burned per spike
    dt_ms: float = 0.2       # ms, fast neural integration step
    hebbian_lr: float = 0.0  # optional E->E Hebbian plasticity rate (0 = static weights)
    # Opt-in Earl Miller cross-frequency gating (slow beta drives GABA interneurons to gate gamma)
    beta_hz: float = 18.0    # Hz, top-down beta gating frequency
    beta_amp: float = 0.0    # top-down beta modulation amplitude onto I-cells (0 = off)
    # Opt-in activity-silent short-term Hebbian/STP facilitation on E->E synapses (0 = off)
    stp_gain: float = 0.0    # max multiplicative synaptic boost from short-term facilitation
    stp_tau_ms: float = 450.0  # ms, decay time constant of short-term synaptic memory trace
    stp_inc: float = 0.12    # facilitation increment per co-active presynaptic spike


NEURAL = NeuralParams()

# Canonical neural presets:
# - NEURAL_HEBBIAN_UNMODULATED: ablation control (Hebbian/STP assemblies, no beta gating)
# - NEURAL_MILLER_HEBBIAN: canonical Earl Miller beta-gamma gated Hebbian/STP organism
NEURAL_HEBBIAN_UNMODULATED = NeuralParams(
    g_exc=0.55,
    g_inh=1.25,
    hebbian_lr=0.015,
    stp_gain=2.40,
    stp_tau_ms=700.0,
    stp_inc=0.22,
    spike_fuel_cost=0.008,
    beta_amp=0.0,
)
NEURAL_MILLER_HEBBIAN = NeuralParams(
    g_exc=0.55,
    g_inh=1.25,
    hebbian_lr=0.015,
    stp_gain=2.40,
    stp_tau_ms=700.0,
    stp_inc=0.22,
    spike_fuel_cost=0.008,
    beta_hz=16.0,
    beta_amp=7.0,
)


@dataclass
class NeuralLayer:
    """Sparse directed E/I spiking network with recovery gate and ATP-coupled pump."""

    n: int
    is_inh: np.ndarray        # bool[n]: True for inhibitory (GABA) interneurons
    w_exc: np.ndarray         # float[n, n]: nonnegative incoming E weights (cols = pre E)
    w_inh: np.ndarray         # float[n, n]: nonnegative incoming I weights (cols = pre I)
    p: NeuralParams = NEURAL
    v: np.ndarray = None
    n_gate: np.ndarray = None
    s_exc: np.ndarray = None
    s_inh: np.ndarray = None
    stp_trace: np.ndarray = None  # float[n]: per-presynaptic-E short-term facilitation trace [0, 1]
    t_ms: float = 0.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def __post_init__(self) -> None:
        if self.v is None:
            self.v = self.rng.uniform(-70.0, -60.0, self.n)
        if self.n_gate is None:
            self.n_gate = np.full(self.n, 0.02, dtype=float)
        if self.s_exc is None:
            self.s_exc = np.zeros(self.n, dtype=float)
        if self.s_inh is None:
            self.s_inh = np.zeros(self.n, dtype=float)
        if self.stp_trace is None:
            self.stp_trace = np.zeros(self.n, dtype=float)

    @classmethod
    def make_ei_network(
        cls,
        n: int = 48,
        inh_frac: float = 0.20,
        conn_prob: float = 0.22,
        seed: int = 30000,
        p: NeuralParams = NEURAL,
    ) -> NeuralLayer:
        """Build a directed E/I network obeying Dale's law (80% E, 20% I)."""
        rng = np.random.default_rng(seed)
        n_inh = max(1, int(round(n * inh_frac)))
        is_inh = np.zeros(n, dtype=bool)
        is_inh[n - n_inh :] = True

        mask = (rng.random((n, n)) < conn_prob) & (~np.eye(n, dtype=bool))
        raw = mask * rng.uniform(0.6, 1.4, (n, n))
        # Normalize incoming E and I degree so dynamics scale cleanly with n
        w_exc = np.where(~is_inh[None, :], raw, 0.0)
        w_inh = np.where(is_inh[None, :], raw, 0.0)
        e_deg = np.maximum(w_exc.sum(axis=1, keepdims=True), 1.0)
        i_deg = np.maximum(w_inh.sum(axis=1, keepdims=True), 1.0)
        w_exc = w_exc / e_deg
        w_inh = w_inh / i_deg
        return cls(n=n, is_inh=is_inh, w_exc=w_exc, w_inh=w_inh, p=p, rng=rng)

    def step_window(
        self,
        duration_ms: float,
        atp: np.ndarray,
        ek_mv: np.ndarray,
        i_ext: np.ndarray | float = 8.0,
        noise_std: float = 1.6,
        beta_amp_override: float | None = None,
        beta_hold: float = 0.0,
    ) -> dict:
        """Integrate fast spiking + E/I synapses for `duration_ms` ms."""
        p = self.p
        dt = p.dt_ms
        n_steps = max(1, int(round(duration_ms / dt)))
        i_ext_arr = np.broadcast_to(np.asarray(i_ext, dtype=float), (self.n,))
        atp_arr = np.clip(np.broadcast_to(np.asarray(atp, dtype=float), (self.n,)), 0.0, 1.0)
        ek_arr = np.broadcast_to(np.asarray(ek_mv, dtype=float), (self.n,))

        v = self.v
        ng = self.n_gate
        se = self.s_exc
        si = self.s_inh

        decay_e = float(np.exp(-dt / p.tau_exc_ms))
        decay_i = float(np.exp(-dt / p.tau_inh_ms))
        decay_stp = float(np.exp(-dt / p.stp_tau_ms)) if p.stp_gain > 0.0 else 1.0
        stp = self.stp_trace
        t_cur = self.t_ms
        two_pi_f = 2.0 * np.pi * p.beta_hz * 1e-3  # rad/ms

        spike_counts = np.zeros(self.n, dtype=int)
        e_spikes_perm = 0
        e_spikes_supp = 0
        v_peak = v.copy()
        v_min = v.copy()
        pop_v_trace = np.empty(n_steps, dtype=float)
        sqrt_dt = float(np.sqrt(dt))

        for step_i in range(n_steps):
            v_prev = v
            m_inf = 1.0 / (1.0 + np.exp(-(v - p.v_na) / p.k_na))
            n_inf = 1.0 / (1.0 + np.exp(-(v - p.v_n) / p.k_n))
            tau_n = p.tau_n_ms / np.cosh((v - p.v_n) / (2.0 * p.k_n))

            g_na = p.g_na * m_inf
            g_k = p.g_k * ng
            ge = p.g_exc * se
            gi = p.g_inh * si
            g_tot = g_na + g_k + p.g_leak + ge + gi

            b_amp = p.beta_amp if beta_amp_override is None else beta_amp_override
            beta_wave = float(np.sin(two_pi_f * t_cur)) if b_amp > 0.0 else 0.0
            # Top-down beta rhythm (Miller framework): high-beta phase excites GABA interneurons
            # and suppresses superficial E-cell excitability; low-beta phase opens gamma burst window.
            if b_amp > 0.0 or beta_hold > 0.0:
                hi_beta = 0.5 * (1.0 + beta_wave) if b_amp > 0.0 else 0.0
                eff_beta = b_amp * hi_beta + beta_hold
                beta_i_drive = np.where(self.is_inh, eff_beta, -0.60 * eff_beta)
            else:
                beta_i_drive = 0.0

            noise = self.rng.normal(0.0, noise_std / sqrt_dt, self.n) if noise_std > 0.0 else 0.0
            drive = (
                g_na * p.e_na
                + g_k * ek_arr
                + p.g_leak * p.e_leak
                + ge * p.e_exc
                + gi * p.e_inh
                - p.pump_mv_ms * atp_arr
                + i_ext_arr
                + beta_i_drive
                + noise
            )
            v = (v + dt * drive) / (1.0 + dt * g_tot)
            ng = (ng + dt * (n_inf / tau_n)) / (1.0 + dt / tau_n)

            # Detect upward 0 mV crossings as action potentials
            spiked = (v > 0.0) & (v_prev <= 0.0)
            se = se * decay_e
            si = si * decay_i
            if p.stp_gain > 0.0:
                stp = stp * decay_stp
            if spiked.any():
                spike_counts += spiked.astype(int)
                e_sp_mask = spiked & ~self.is_inh
                e_sp = e_sp_mask.astype(float)
                i_sp = (spiked & self.is_inh).astype(float)
                if e_sp_mask.any():
                    if b_amp > 0.0:
                        cnt_e = int(e_sp_mask.sum())
                        if beta_wave < 0.0:
                            e_spikes_perm += cnt_e
                        else:
                            e_spikes_supp += cnt_e
                    if p.stp_gain > 0.0:
                        atp_rel = 0.25 + 0.75 * atp_arr
                        stp = np.minimum(1.0, stp + p.stp_inc * e_sp * atp_rel)
                        se = se + self.w_exc @ (e_sp * atp_rel * (1.0 + p.stp_gain * stp))
                    else:
                        se = se + self.w_exc @ e_sp
                if i_sp.any():
                    si = si + self.w_inh @ i_sp
                if p.hebbian_lr > 0.0 and e_sp_mask.any():
                    co = np.outer(e_sp, e_sp) * (self.w_exc > 0.0)
                    self.w_exc = np.clip(self.w_exc + p.hebbian_lr * co, 0.0, 1.5)

            v_peak = np.maximum(v_peak, v)
            v_min = np.minimum(v_min, v)
            pop_v_trace[step_i] = float(v[~self.is_inh].mean())
            t_cur += dt

        self.v, self.n_gate, self.s_exc, self.s_inh = v, ng, se, si
        self.stp_trace = stp
        self.t_ms = t_cur
        return {
            "spike_counts": spike_counts,
            "v_peak": v_peak,
            "v_min": v_min,
            "pop_v_trace": pop_v_trace,
            "e_spikes_permissive": e_spikes_perm,
            "e_spikes_suppressive": e_spikes_supp,
        }


def _dominant_rhythm_hz(trace: np.ndarray, dt_ms: float, f_lo: float = 10.0, f_hi: float = 120.0) -> tuple[float, float]:
    """Return (peak_freq_hz, band_power_ratio) of mean excitatory population voltage."""
    x = trace - trace.mean()
    if x.std() < 1e-6:
        return 0.0, 0.0
    freqs = np.fft.rfftfreq(len(x), d=dt_ms * 1e-3)
    psd = np.abs(np.fft.rfft(x)) ** 2
    band = (freqs >= f_lo) & (freqs <= f_hi)
    if not band.any() or psd[1:].sum() <= 0.0:
        return 0.0, 0.0
    peak_idx = int(np.argmax(psd[band]))
    peak_hz = float(freqs[band][peak_idx])
    ratio = float(psd[band].sum() / psd[1:].sum())
    return round(peak_hz, 1), round(ratio, 3)


@dataclass
class NeuroGlialOrganism:
    """Fast spiking neural layer coupled to an underlying somatic/glial bioelectric sheet."""

    glia: be.BioelectricTissue
    neurons: NeuralLayer
    neuron_to_glia: np.ndarray  # int[n_neurons] mapping each neuron to its local glial cell
    energy: TissueEnergetics
    glial_mito: np.ndarray
    glial_fuel: np.ndarray
    neural_mito: np.ndarray
    neural_fuel: np.ndarray
    w_glial_gj: np.ndarray
    plastic_glia: bool = True
    max_ledger_error: float = 0.0

    @classmethod
    def create(
        cls,
        glia_w: int = 6,
        glia_h: int = 4,
        neurons_per_glia: int = 2,
        seed: int = 30000,
        neural_params: NeuralParams = NEURAL,
        glial_gj_mode: str = "plastic",
    ) -> NeuroGlialOrganism:
        n_glia = glia_w * glia_h
        n_neurons = n_glia * neurons_per_glia
        edges = be.grid_edges(glia_w, glia_h)
        glia = be.BioelectricTissue(n_glia, edges, p=be.BIO_SOMATIC, rng=np.random.default_rng(seed))
        glia.relax(atp=1.0, steps=80)

        neurons = NeuralLayer.make_ei_network(n=n_neurons, seed=seed + 100, p=neural_params)
        neuron_to_glia = np.repeat(np.arange(n_glia, dtype=int), neurons_per_glia)

        init_w = 0.0 if glial_gj_mode == "none" else (0.25 if glial_gj_mode == "uniform" else 0.15)
        w_glial_gj = np.full(len(edges), init_w, dtype=float)
        glia.junction = w_glial_gj.copy()

        energy = TissueEnergetics(bs.ESSENTIAL, bs.OPTIONAL)
        return cls(
            glia=glia,
            neurons=neurons,
            neuron_to_glia=neuron_to_glia,
            energy=energy,
            glial_mito=np.ones(n_glia, dtype=float),
            glial_fuel=np.full(n_glia, bs.NORMAL_FUEL, dtype=float),
            neural_mito=np.ones(n_neurons, dtype=float),
            neural_fuel=np.full(n_neurons, bs.NORMAL_FUEL, dtype=float),
            w_glial_gj=w_glial_gj,
            plastic_glia=(glial_gj_mode == "plastic"),
        )

    def step(
        self,
        window_ms: float = 25.0,
        glial_inflow: np.ndarray | None = None,
        neural_i_ext: np.ndarray | float = 9.0,
        noise_std: float = 1.6,
        beta_amp_override: float | None = None,
        beta_hold: float = 0.0,
    ) -> dict:
        """Advance coupled neuro-glial system by `window_ms` ms with exact fuel conservation."""
        n_g = self.glia.n
        n_n = self.neurons.n
        dt_s = window_ms * 1e-3

        # 1. Replenish glial fuel inflow (neurons rely primarily on glial lactate shuttle + modest basal supply)
        g_in = np.full(n_g, bs.NORMAL_FUEL, dtype=float) if glial_inflow is None else glial_inflow
        self.glial_fuel = 0.25 * self.glial_fuel + 0.75 * g_in

        # 2. Conserved fuel diffusion across the glial gap-junction syncytium
        e_a, e_b = self.glia._a, self.glia._b
        pre_total = float(self.glial_fuel.sum() + self.neural_fuel.sum())
        for _ in range(8):
            flux = 0.24 * self.w_glial_gj * (self.glial_fuel[e_b] - self.glial_fuel[e_a])
            self.glial_fuel = (
                self.glial_fuel + np.bincount(e_a, flux, n_g) - np.bincount(e_b, flux, n_g)
            )

        # 3. Conserved Astrocyte-Neuron Lactate Shuttle (glia -> overlying neurons)
        # Neurons pull fuel from their local glial cell whenever neural_fuel < NORMAL_FUEL
        n_deficit = np.maximum(0.0, bs.NORMAL_FUEL - self.neural_fuel)
        demand_per_g = np.bincount(self.neuron_to_glia, n_deficit, n_g)
        avail_per_g = np.maximum(0.0, self.glial_fuel - bs.ESSENTIAL * 0.55)
        frac_served = np.where(demand_per_g > 1e-12, np.minimum(1.0, avail_per_g / np.maximum(demand_per_g, 1e-12)), 0.0)
        shuttle_n = n_deficit * frac_served[self.neuron_to_glia]
        shuttle_g = np.bincount(self.neuron_to_glia, shuttle_n, n_g)
        self.glial_fuel = self.glial_fuel - shuttle_g
        self.neural_fuel = self.neural_fuel + shuttle_n
        post_total = float(self.glial_fuel.sum() + self.neural_fuel.sum())
        self.max_ledger_error = max(self.max_ledger_error, abs(pre_total - post_total))

        # 4. Serve ATP via TissueEnergetics for both layers
        g_out = self.energy.serve(self.glial_mito, self.glial_fuel, np.zeros(n_g))
        g_ess = np.clip(g_out["essential"] / bs.ESSENTIAL, 0.0, 1.0)
        g_atp = np.clip(g_ess / bs.PUMP_SHARE, 0.0, 1.0)

        n_out = self.energy.serve(self.neural_mito, self.neural_fuel, np.zeros(n_n))
        n_ess = np.clip(n_out["essential"] / bs.ESSENTIAL, 0.0, 1.0)
        n_atp = np.clip(n_ess / bs.PUMP_SHARE, 0.0, 1.0)

        # 5. Compute glial-modulated E_K for each neuron and step fast neural dynamics
        ek_glia = np.minimum(-25.0, self.neurons.p.e_k + self.glia.p.k_ext_ek_gain_mV * self.glia.k_ext)
        ek_neurons = ek_glia[self.neuron_to_glia]
        n_res = self.neurons.step_window(window_ms, atp=n_atp, ek_mv=ek_neurons, i_ext=neural_i_ext, noise_std=noise_std, beta_amp_override=beta_amp_override, beta_hold=beta_hold)

        # 6. Spikes burn neural fuel and dump extracellular K+ into the underlying glial cell
        spikes = n_res["spike_counts"]
        burn = np.minimum(self.neural_fuel, spikes * self.neurons.p.spike_fuel_cost + 0.025)
        self.neural_fuel = self.neural_fuel - burn

        k_load_per_glia = np.bincount(
            self.neuron_to_glia,
            spikes * self.neurons.p.spike_k_release / max(dt_s, 1e-6),
            n_g,
        )
        self.glia.step_k_ext(k_load_per_glia, g_atp, dt_s, gj_weights=self.w_glial_gj)

        # 7. Plastic glial gap-junction upregulation on fuel/K+ deficit gradients
        if self.plastic_glia:
            deficit = (1.0 - g_ess) + 0.25 * np.clip(self.glia.k_ext, 0.0, 2.0)
            grad = np.abs(deficit[e_a] - deficit[e_b])
            self.w_glial_gj = np.clip(self.w_glial_gj + 0.45 * grad - 0.03 * (self.w_glial_gj - 0.12), 0.05, 1.0)
            self.glia.junction = self.w_glial_gj.copy()

        # 8. Relax somatic/glial membrane voltage briefly (2 fast steps = 0.24 s equivalent)
        self.glia.relax(atp=g_atp, steps=2, electrical_s=dt_s)

        return {
            "spikes": spikes,
            "e_spikes_permissive": n_res["e_spikes_permissive"],
            "e_spikes_suppressive": n_res["e_spikes_suppressive"],
            "v_peak": n_res["v_peak"],
            "v_min": n_res["v_min"],
            "pop_v_trace": n_res["pop_v_trace"],
            "g_atp": g_atp,
            "n_atp": n_atp,
            "k_ext": self.glia.k_ext.copy(),
        }


def run_neuro_glial_study(seed: int = 30000, n_windows: int = 40, window_ms: float = 25.0) -> dict:
    """Run 4-arm coupled neuro-glial benchmark (1.0 s total neural time per arm).

    Arms:
    1. `healthy_plastic_glia`: full E/I balance + plastic glial syncytium.
    2. `disinhibited_no_gaba`: inhibitory synapses blocked (g_inh = 0) -> hyperactive K+ storm.
    3. `knockout_blocked_glia`: 95% focal fuel knockout on left 2 columns of glia, glial GJ = 0.
    4. `knockout_plastic_glia`: same focal glial knockout with plastic glial GJ rescue.
    """
    from dataclasses import replace

    t0 = time.perf_counter()
    glia_w, glia_h = 6, 4
    cols_g = np.arange(glia_w * glia_h) % glia_w
    lesion_g = cols_g < 2

    arm_specs = {
        "healthy_plastic_glia": (NEURAL, "plastic", False),
        "disinhibited_no_gaba": (replace(NEURAL, g_inh=0.0), "plastic", False),
        "knockout_blocked_glia": (NEURAL, "none", True),
        "knockout_plastic_glia": (NEURAL, "plastic", True),
    }

    arms = {}
    for name, (n_params, gj_mode, do_ko) in arm_specs.items():
        org = NeuroGlialOrganism.create(
            glia_w=glia_w,
            glia_h=glia_h,
            neurons_per_glia=2,
            seed=seed,
            neural_params=n_params,
            glial_gj_mode=gj_mode,
        )
        lesion_n = lesion_g[org.neuron_to_glia]
        traces = []
        total_spikes = np.zeros(org.neurons.n, dtype=int)
        max_v = np.full(org.neurons.n, -100.0)
        min_v = np.full(org.neurons.n, 100.0)
        late_n_atp_lesion = []
        late_k_ext_lesion = []
        late_spikes_lesion = 0

        for wi in range(n_windows):
            inflow = np.full(org.glia.n, bs.NORMAL_FUEL, dtype=float)
            if do_ko and wi >= 8:
                inflow[lesion_g] = bs.NORMAL_FUEL * 0.05
            out = org.step(window_ms=window_ms, glial_inflow=inflow, neural_i_ext=7.0)
            total_spikes += out["spikes"]
            max_v = np.maximum(max_v, out["v_peak"])
            min_v = np.minimum(min_v, out["v_min"])
            if wi >= 8:
                traces.append(out["pop_v_trace"])
                late_n_atp_lesion.append(float(out["n_atp"][lesion_n].mean()))
                late_k_ext_lesion.append(float(out["k_ext"][lesion_g].mean()))
                late_spikes_lesion += int(out["spikes"][lesion_n].sum())

        full_trace = np.concatenate(traces)
        peak_hz, band_ratio = _dominant_rhythm_hz(full_trace, n_params.dt_ms)
        total_s = (n_windows * window_ms) * 1e-3
        late_s = ((n_windows - 8) * window_ms) * 1e-3
        mean_rate_hz = float(total_spikes.mean() / total_s)
        lesion_rate_hz = float(late_spikes_lesion / (int(lesion_n.sum()) * late_s))

        arms[name] = {
            "mean_firing_hz": round(mean_rate_hz, 1),
            "lesion_firing_hz": round(lesion_rate_hz, 1),
            "spike_peak_mV": round(float(max_v.max()), 1),
            "spike_reset_mV": round(float(min_v.min()), 1),
            "dominant_rhythm_hz": peak_hz,
            "rhythm_band_ratio": band_ratio,
            "mean_lesion_neural_atp": round(float(np.mean(late_n_atp_lesion)), 3),
            "mean_lesion_k_ext": round(float(np.mean(late_k_ext_lesion)), 3),
            "final_glial_lesion_vm_mV": round(float(org.glia.v[lesion_g].mean()), 2),
            "final_boundary_gj_w": round(float(org.w_glial_gj[lesion_g[org.glia._a] ^ lesion_g[org.glia._b]].mean()), 3),
            "max_ledger_error": float(org.max_ledger_error),
        }

    h = arms["healthy_plastic_glia"]
    d = arms["disinhibited_no_gaba"]
    kb = arms["knockout_blocked_glia"]
    kp = arms["knockout_plastic_glia"]
    checks = {
        "healthy_clean_spikes_and_reset": bool(h["spike_peak_mV"] > 15.0 and h["spike_reset_mV"] < -60.0),
        "disinhibition_raises_firing_and_k_ext": bool(
            d["mean_firing_hz"] > h["mean_firing_hz"] + 5.0 and d["mean_lesion_k_ext"] > h["mean_lesion_k_ext"]
        ),
        "plastic_glia_rescues_neural_atp": bool(kp["mean_lesion_neural_atp"] > kb["mean_lesion_neural_atp"] + 0.25),
        "plastic_glia_lowers_k_ext": bool(kp["mean_lesion_k_ext"] < kb["mean_lesion_k_ext"]),
        "max_ledger_error": max(a["max_ledger_error"] for a in arms.values()),
    }
    return {
        "study": "neuro_glial_coupled_layer",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "arms": arms,
        "checks": checks,
    }


def _make_wm_organism(
    seed: int,
    neural_params: NeuralParams,
    glial_gj_mode: str,
) -> tuple[NeuroGlialOrganism, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 48-neuron / 24-glia organism with two clustered Hebbian E-assemblies.

    - Assembly A (16 E neurons): sits directly over the left 2 glial columns (`lesion_g`).
    - Assembly B (16 E neurons): sits over the right 2 glial columns (healthy glia).
    - Shared pool (6 E + 10 I neurons): middle 2 glial columns, providing global E/I competition.
    """
    org = NeuroGlialOrganism.create(
        glia_w=6,
        glia_h=4,
        neurons_per_glia=2,
        seed=seed,
        neural_params=neural_params,
        glial_gj_mode=glial_gj_mode,
    )
    cols_g = np.arange(org.glia.n) % 6
    lesion_g = cols_g < 2
    right_g = cols_g >= 4

    # Assign 16 E neurons to left (A), 16 E neurons to right (B), 6 E + 10 I to middle
    e_idx = np.nonzero(~org.neurons.is_inh)[0]
    i_idx = np.nonzero(org.neurons.is_inh)[0]
    asm_a = e_idx[:16]
    asm_b = e_idx[16:32]
    mid_e = e_idx[32:]

    left_g_cells = np.nonzero(lesion_g)[0]
    right_g_cells = np.nonzero(right_g)[0]
    mid_g_cells = np.nonzero(~lesion_g & ~right_g)[0]

    n2g = np.zeros(org.neurons.n, dtype=int)
    n2g[asm_a] = np.repeat(left_g_cells, 2)
    n2g[asm_b] = np.repeat(right_g_cells, 2)
    mid_pool = np.concatenate([mid_e, i_idx])
    n2g[mid_pool] = np.repeat(mid_g_cells, 2)
    org.neuron_to_glia = n2g

    # Strengthen recurrent Hebbian clusters within Assembly A and Assembly B
    w_e = org.neurons.w_exc.copy()
    mask_a = np.zeros(org.neurons.n, dtype=bool)
    mask_b = np.zeros(org.neurons.n, dtype=bool)
    mask_a[asm_a] = True
    mask_b[asm_b] = True
    rng = np.random.default_rng(seed + 777)
    w_e = np.zeros_like(w_e)
    for m in (mask_a, mask_b):
        intra = np.outer(m, m) & (~np.eye(org.neurons.n, dtype=bool))
        w_e = np.where(intra, rng.uniform(0.036, 0.056, w_e.shape), w_e)
    # Global E->I competition so active assembly recruits GABA inhibition against rival assembly
    w_e[org.neurons.is_inh, :] = rng.uniform(0.03, 0.06, (int(org.neurons.is_inh.sum()), org.neurons.n))
    w_e[:, org.neurons.is_inh] = 0.0
    org.neurons.w_exc = w_e
    return org, lesion_g, mask_a, mask_b


def run_wm_beta_gamma_study(seeds: tuple[int, ...] = (30000, 30001, 30002)) -> dict:
    """Balanced 2AFC (Cue-A and Cue-B) test of Earl Miller beta-gamma cross-frequency gating
    vs. Hebbian working memory, and whether focal glial failure selectively breaks working
    memory before baseline spiking.

    Each seed runs BOTH a Cue-A trial and a Cue-B trial (1.25 s = 50 windows x 25 ms):
    - Cue (0..250 ms): brief excitatory cue to either Assembly A or Assembly B.
    - Delay (250..1000 ms): cue OFF; network relies on Hebbian/STP trace + beta-gated gamma bursts.
    - Readout (1000..1250 ms): weak nonspecific probe to BOTH A and B.
    True 2AFC working-memory discrimination = 0.5 * (sel_cueA - sel_cueB), which cannot be
    fooled by one-sided hyperexcitability when glia fail beneath Assembly A.
    """
    from dataclasses import replace

    t0 = time.perf_counter()
    base_wm = replace(
        NEURAL,
        g_exc=0.55,
        g_inh=1.25,
        hebbian_lr=0.015,
        stp_gain=2.40,
        stp_tau_ms=700.0,
        stp_inc=0.22,
        spike_fuel_cost=0.008,
    )
    beta_wm = replace(base_wm, beta_hz=16.0, beta_amp=7.0)

    arm_specs = {
        "unmodulated_hebbian": (base_wm, "plastic", False),
        "beta_gated_hebbian": (beta_wm, "plastic", False),
        "focal_glial_failure_blocked": (beta_wm, "none", True),
        "focal_glial_failure_plastic_glia": (beta_wm, "plastic", True),
    }

    arms = {}
    for name, (n_params, gj_mode, do_ko) in arm_specs.items():
        discs, sel_as, sel_bs, pacs, base_rates, atp_as, k_as, errs = [], [], [], [], [], [], [], []
        for seed in seeds:
            trial_sels = {}
            for cue in ("A", "B"):
                org, lesion_g, mask_a, mask_b = _make_wm_organism(seed, n_params, gj_mode)
                cue_mask = mask_a if cue == "A" else mask_b
                sp_a_delay = 0
                sp_b_delay = 0
                sp_all_delay = 0
                perm_sp = 0
                supp_sp = 0
                atp_a_list = []
                k_a_list = []

                for wi in range(50):
                    inflow = np.full(org.glia.n, bs.NORMAL_FUEL, dtype=float)
                    if do_ko and wi >= 4:
                        inflow[lesion_g] = bs.NORMAL_FUEL * 0.05

                    i_ext = np.full(org.neurons.n, 3.3, dtype=float)
                    if wi < 10:
                        i_ext[cue_mask] += 4.2
                    elif wi >= 40:
                        i_ext[mask_a | mask_b] += 1.0

                    out = org.step(window_ms=25.0, glial_inflow=inflow, neural_i_ext=i_ext, noise_std=0.75)
                    if wi >= 14:  # late delay + readout (350..1250 ms = 0.90 s)
                        sp = out["spikes"]
                        sp_a_delay += int(sp[mask_a].sum())
                        sp_b_delay += int(sp[mask_b].sum())
                        sp_all_delay += int(sp.sum())
                        perm_sp += int(out["e_spikes_permissive"])
                        supp_sp += int(out["e_spikes_suppressive"])
                        atp_a_list.append(float(out["n_atp"][mask_a].mean()))
                        k_a_list.append(float(out["k_ext"][lesion_g].mean()))

                dur_s = 36 * 0.025
                ra = sp_a_delay / (16 * dur_s)
                rb = sp_b_delay / (16 * dur_s)
                rall = sp_all_delay / (org.neurons.n * dur_s)
                trial_sels[cue] = (ra - rb) / max(ra + rb, 1e-6)
                pac = perm_sp / max(supp_sp, 1) if n_params.beta_amp > 0.0 else 1.0

                pacs.append(pac)
                base_rates.append(rall)
                atp_as.append(float(np.mean(atp_a_list)))
                k_as.append(float(np.mean(k_a_list)))
                errs.append(org.max_ledger_error)

            sel_as.append(trial_sels["A"])
            sel_bs.append(trial_sels["B"])
            discs.append(0.5 * (trial_sels["A"] - trial_sels["B"]))

        arms[name] = {
            "wm_discrimination_2afc": round(float(np.mean(discs)), 3),
            "cueA_selectivity": round(float(np.mean(sel_as)), 3),
            "cueB_selectivity": round(float(np.mean(sel_bs)), 3),
            "pac_permissive_over_suppressive": round(float(np.mean(pacs)), 2),
            "baseline_spiking_hz": round(float(np.mean(base_rates)), 1),
            "assembly_A_neural_atp": round(float(np.mean(atp_as)), 3),
            "assembly_A_k_ext": round(float(np.mean(k_as)), 3),
            "max_ledger_error": float(max(errs)),
        }

    u = arms["unmodulated_hebbian"]
    b = arms["beta_gated_hebbian"]
    fb = arms["focal_glial_failure_blocked"]
    fp = arms["focal_glial_failure_plastic_glia"]
    checks = {
        "beta_gates_gamma_bursts_pac_gt_1_3": bool(b["pac_permissive_over_suppressive"] > 1.3),
        "beta_gated_retains_2afc_wm": bool(b["wm_discrimination_2afc"] > 0.30),
        "beta_saves_spiking_and_k_ext_vs_unmodulated": bool(
            b["baseline_spiking_hz"] < u["baseline_spiking_hz"] - 5.0
            and b["assembly_A_k_ext"] < u["assembly_A_k_ext"] - 0.10
        ),
        "glial_failure_breaks_2afc_wm": bool(fb["wm_discrimination_2afc"] < b["wm_discrimination_2afc"] - 0.15),
        "baseline_spiking_survives_glial_failure": bool(fb["baseline_spiking_hz"] > 0.70 * b["baseline_spiking_hz"]),
        "plastic_glia_rescues_2afc_wm": bool(fp["wm_discrimination_2afc"] > fb["wm_discrimination_2afc"] + 0.15),
        "max_ledger_error": max(a["max_ledger_error"] for a in arms.values()),
    }
    return {
        "study": "wm_beta_gamma_glial_failure",
        "seeds": list(seeds),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "arms": arms,
        "checks": checks,
    }


def run_distractor_resistance_study(seeds: tuple[int, ...] = (30000, 30001, 30002)) -> dict:
    """Balanced 2AFC distractor-resistance test: Miller beta shield vs. unmodulated Hebbian
    working memory, plus focal glial failure and plastic glial rescue.

    Protocol (1.25 s = 50 windows x 25 ms per trial; balanced Cue-A and Cue-B trials):
    - Cue (0..250 ms, windows 0..9): brief excitatory cue (+4.2) to target assembly (A or B).
    - Early Delay (250..500 ms, windows 10..19): cue OFF.
    - Distractor (500..650 ms, windows 20..25): competing distractor pulse (+3.4) injected
      into the NON-target assembly. In Miller beta-shield arms, top-down beta power surges
      (beta_amp = 14.0) during the distractor window to gate out sensory interference while
      the target assembly's activity-silent STP trace rides out the distractor.
    - Post-Distractor Delay + Readout (650..1250 ms, windows 26..49): weak nonspecific probe
      (+1.0) to BOTH A and B during windows 40..49.
    """
    t0 = time.perf_counter()

    arm_specs = {
        "unmodulated_hebbian_distractor": (NEURAL_HEBBIAN_UNMODULATED, "plastic", False, 0.0),
        "oscillatory_beta_no_shield": (NEURAL_MILLER_HEBBIAN, "plastic", False, 0.0),
        "miller_beta_shield_distractor": (NEURAL_MILLER_HEBBIAN, "plastic", False, 8.5),
        "miller_distractor_blocked_glia": (NEURAL_MILLER_HEBBIAN, "none", True, 8.5),
        "miller_distractor_plastic_glia": (NEURAL_MILLER_HEBBIAN, "plastic", True, 8.5),
    }

    arms = {}
    for name, (n_params, gj_mode, do_ko, shield_hold) in arm_specs.items():
        discs, sel_as, sel_bs, intr_rates, base_rates, atp_as, k_as, errs = [], [], [], [], [], [], [], []
        for seed in seeds:
            trial_sels = {}
            for cue in ("A", "B"):
                org, lesion_g, mask_a, mask_b = _make_wm_organism(seed, n_params, gj_mode)
                cue_mask = mask_a if cue == "A" else mask_b
                dist_mask = mask_b if cue == "A" else mask_a

                sp_a_post = 0
                sp_b_post = 0
                sp_all_post = 0
                sp_dist_win = 0
                atp_a_list = []
                k_a_list = []

                for wi in range(50):
                    inflow = np.full(org.glia.n, bs.NORMAL_FUEL, dtype=float)
                    if do_ko and wi >= 4:
                        inflow[lesion_g] = bs.NORMAL_FUEL * 0.05

                    i_ext = np.full(org.neurons.n, 3.3, dtype=float)
                    b_hold = 0.0
                    if wi < 10:
                        i_ext[cue_mask] += 4.2
                    elif 20 <= wi < 26:
                        # Competing distractor into non-target assembly (500..650 ms)
                        i_ext[dist_mask] += 3.4
                        b_hold = shield_hold
                    elif wi >= 40:
                        i_ext[mask_a | mask_b] += 1.0

                    out = org.step(
                        window_ms=25.0,
                        glial_inflow=inflow,
                        neural_i_ext=i_ext,
                        noise_std=0.75,
                        beta_hold=b_hold,
                    )
                    sp = out["spikes"]
                    if 20 <= wi < 26:
                        sp_dist_win += int(sp[dist_mask].sum())
                    if wi >= 28:  # post-distractor retention + readout (700..1250 ms = 0.55 s)
                        sp_a_post += int(sp[mask_a].sum())
                        sp_b_post += int(sp[mask_b].sum())
                        sp_all_post += int(sp.sum())
                        atp_a_list.append(float(out["n_atp"][mask_a].mean()))
                        k_a_list.append(float(out["k_ext"][lesion_g].mean()))

                dur_post_s = 22 * 0.025
                dur_dist_s = 6 * 0.025
                ra = sp_a_post / (16 * dur_post_s)
                rb = sp_b_post / (16 * dur_post_s)
                rall = sp_all_post / (org.neurons.n * dur_post_s)
                rdist = sp_dist_win / (16 * dur_dist_s)
                trial_sels[cue] = (ra - rb) / max(ra + rb, 1e-6)

                intr_rates.append(rdist)
                base_rates.append(rall)
                atp_as.append(float(np.mean(atp_a_list)))
                k_as.append(float(np.mean(k_a_list)))
                errs.append(org.max_ledger_error)

            sel_as.append(trial_sels["A"])
            sel_bs.append(trial_sels["B"])
            discs.append(0.5 * (trial_sels["A"] - trial_sels["B"]))

        arms[name] = {
            "post_distractor_2afc": round(float(np.mean(discs)), 3),
            "cueA_selectivity": round(float(np.mean(sel_as)), 3),
            "cueB_selectivity": round(float(np.mean(sel_bs)), 3),
            "distractor_evoked_hz": round(float(np.mean(intr_rates)), 1),
            "post_baseline_spiking_hz": round(float(np.mean(base_rates)), 1),
            "assembly_A_neural_atp": round(float(np.mean(atp_as)), 3),
            "assembly_A_k_ext": round(float(np.mean(k_as)), 3),
            "max_ledger_error": float(max(errs)),
        }

    u = arms["unmodulated_hebbian_distractor"]
    m = arms["miller_beta_shield_distractor"]
    gb = arms["miller_distractor_blocked_glia"]
    gp = arms["miller_distractor_plastic_glia"]
    checks = {
        "miller_beta_suppresses_distractor_firing": bool(m["distractor_evoked_hz"] < u["distractor_evoked_hz"] - 10.0),
        "miller_beta_beats_unmodulated_2afc": bool(m["post_distractor_2afc"] > u["post_distractor_2afc"] + 0.10),
        "blocked_glia_degrades_post_distractor_2afc": bool(gb["post_distractor_2afc"] < m["post_distractor_2afc"] - 0.15),
        "plastic_glia_rescues_post_distractor_2afc": bool(gp["post_distractor_2afc"] > gb["post_distractor_2afc"] + 0.15),
        "max_ledger_error": max(a["max_ledger_error"] for a in arms.values()),
    }
    return {
        "study": "distractor_resistance_miller_beta_vs_hebbian",
        "seeds": list(seeds),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "arms": arms,
        "checks": checks,
    }

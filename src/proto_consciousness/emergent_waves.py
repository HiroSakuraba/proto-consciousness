"""Local phase coupling and a slow planar drive control.

Replaces the externally prescribed BFS phase schedule in ``wave_study.py`` with
locally coupled phase oscillators driven by physiological urgency (Miller):

- **Slow alpha/beta band** (``theta``): each cell updates its phase from local
  nearest-neighbor coupling plus an urgency-driven frequency shift:
      theta_i(t+1) = (theta_i + omega_i + K * sum_j sin(theta_j - theta_i - lag) + gamma * D_eff_i) mod 2pi
  When a patch experiences high urgency ``D_eff``, it becomes a faster pacemaker
  and launches an emergent outward traveling wave across the lattice.
- **Fast gamma content bursts** (``bursts``): distinct typed content packets
  (``"shortage"``, ``"link_fault"``, ``"brownout"``) propagate only across cells
  whose slow phase stencil is open (``cos(theta_i) >= gate_threshold``), enabling
  Spatial Computing without rewiring.
- **Slow planar drive control**: adds a slow planar rhythm to the oscillator
  update. Propagation uses the same measured phase gate in every condition.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import pi
from statistics import mean

import numpy as np

from .front_study import (
    ANNOUNCED_LOAD,
    EXERCISE_LOAD,
    STRESS_TICKS,
    WIDTH,
    Front,
    SheetNetwork,
    affected_sites,
    sheet_links,
)
from .tissue import NODE_ALARM, PREPARE_COST, Metabolism, Physiology
from .valence_field import DEFAULT_STRESS_COUPLING, ValenceTissue
from .vesicles import DemandNotice, IntakeRule, VesicleChannel

BASE_OMEGA = 2.0 * pi / 6.0  # ~6-tick emergent alpha/beta cycle
ANESTHESIA_OMEGA = 2.0 * pi / 20.0  # ~20-tick slow planar delta wave
COUPLING_K = 0.28
PHASE_LAG = 0.22
URGENCY_FREQ_GAIN = 0.35
GATE_COS_THRESHOLD = 0.15
WAVE_HOP_COST = 0.008
MIN_FORWARD_PHASE = 0.10


@dataclass(frozen=True)
class FastBurst:
    """Fast gamma-band content packet gated by slow alpha/beta phase stencils."""

    kind: str  # "shortage", "link_fault", or "brownout"
    origin: int
    load: float
    due: int
    ttl: int


@dataclass
class WaveTissue(ValenceTissue):
    """ValenceTissue with emergent Kuramoto oscillators and dual-band Spatial Computing."""

    wave_seed: int = 0
    coupling_k: float = COUPLING_K
    anesthesia_strength: float = 0.0
    min_forward_phase: float | None = None
    phase_gate_bursts: bool = True
    theta: np.ndarray = field(init=False)
    omega: np.ndarray = field(init=False)
    anesthesia_phase: float = field(default=0.0, init=False)
    bursts: dict[tuple[int, int], FastBurst] = field(default_factory=dict, init=False)
    _burst_receivers: dict[int, set[int]] = field(default_factory=dict, init=False, repr=False)
    _next_burst_id: int = field(default=0, init=False, repr=False)
    wave_gated_propagations: int = field(default=0, init=False)
    wave_preparations: int = field(default=0, init=False)
    order_parameter_history: list[float] = field(default_factory=list, init=False)
    spatial_gradient_history: list[float] = field(default_factory=list, init=False)
    _edges_u: np.ndarray = field(init=False, repr=False)
    _edges_v: np.ndarray = field(init=False, repr=False)
    _deg: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.min_forward_phase is not None and not 0.0 <= self.min_forward_phase < pi / 2:
            raise ValueError("Minimum forward phase must lie in [0, pi/2)")
        n = self.network.size
        rng = np.random.default_rng(self.wave_seed)
        self.theta = rng.uniform(0.0, 2.0 * pi, size=n)
        self.omega = BASE_OMEGA + rng.normal(0.0, 0.025, size=n)
        u_list: list[int] = []
        v_list: list[int] = []
        for i, nbrs in enumerate(self.baseline_contacts):
            for j in nbrs:
                u_list.append(i)
                v_list.append(j)
        self._edges_u = np.array(u_list, dtype=int)
        self._edges_v = np.array(v_list, dtype=int)
        self._deg = np.maximum(
            np.array([len(nbrs) for nbrs in self.baseline_contacts], dtype=float), 1.0
        )

    def slow_gate_open(self) -> np.ndarray:
        """Boolean spatial stencil: cells whose slow alpha/beta phase is open."""
        return np.cos(self.theta) >= GATE_COS_THRESHOLD

    def kuramoto_order_parameter(self) -> float:
        """Global phase coherence R in [0, 1] across the active sheet."""
        half = self.network.size // 2
        z = np.exp(1j * self.theta[half:])
        return float(np.abs(np.mean(z)))

    def mean_phase_gradient(self) -> float:
        """Mean absolute nearest-neighbor phase difference (traveling wave structure)."""
        if len(self._edges_u) == 0:
            return 0.0
        diff = np.angle(np.exp(1j * (self.theta[self._edges_v] - self.theta[self._edges_u])))
        return float(np.mean(np.abs(diff)))

    def _step_oscillators(self) -> None:
        n = self.network.size
        # Vectorized nearest-neighbor Kuramoto coupling with spatial phase lag.
        sin_diff = np.sin(self.theta[self._edges_v] - self.theta[self._edges_u] - PHASE_LAG)
        coupling = np.zeros(n, dtype=float)
        np.add.at(coupling, self._edges_u, sin_diff)
        coupling = (self.coupling_k / self._deg) * coupling

        # Urgency speeds up local pacemakers, launching outward traveling waves.
        urgency_shift = URGENCY_FREQ_GAIN * self.d_eff

        if self.anesthesia_strength > 0.0:
            # An external slow planar drive pulls local oscillator phases.
            self.anesthesia_phase = (self.anesthesia_phase + ANESTHESIA_OMEGA) % (2.0 * pi)
            cols = np.arange(n) % WIDTH
            planar_target = (self.anesthesia_phase - 0.04 * cols) % (2.0 * pi)
            anesthesia_pull = self.anesthesia_strength * np.sin(planar_target - self.theta)
            # Slow delta suppresses natural beta frequency.
            eff_omega = self.omega * max(0.25, 1.0 - 0.65 * self.anesthesia_strength)
            self.theta = (self.theta + eff_omega + coupling + urgency_shift + anesthesia_pull) % (
                2.0 * pi
            )
        else:
            self.theta = (self.theta + self.omega + coupling + urgency_shift) % (2.0 * pi)

        self.order_parameter_history.append(self.kuramoto_order_parameter())
        self.spatial_gradient_history.append(self.mean_phase_gradient())

    def inject_burst(self, node: int, burst: FastBurst) -> None:
        """Seed a fast gamma-band content burst at ``node``."""
        if burst.ttl < 1 or node == self.network.failed:
            return
        wave = self._next_burst_id
        self._next_burst_id += 1
        self._burst_receivers[wave] = {node}
        self.bursts[wave, node] = burst

    def _propagate_bursts(self) -> None:
        if not self.bursts:
            return
        gate = self.slow_gate_open() if self.phase_gate_bursts else np.ones(self.network.size, dtype=bool)
        next_bursts: dict[tuple[int, int], FastBurst] = {}
        for (wave, node), burst in self.bursts.items():
            if node == self.network.failed or self.tick >= burst.due:
                continue
            if not gate[node]:
                if burst.ttl > 1:
                    next_bursts[wave, node] = replace(burst, ttl=burst.ttl - 1)
                continue
            if burst.kind == "shortage" and node not in self.prepared and node not in self.stressed:
                if self.prepare(node, burst.load, burst.due - self.tick):
                    self.wave_preparations += 1
            if burst.ttl <= 1:
                continue
            receivers = self._burst_receivers[wave]
            for nbr in self.baseline_contacts[node]:
                if nbr == self.network.failed or nbr in receivers or not gate[nbr]:
                    continue
                if self.min_forward_phase is not None:
                    phase_drop = (self.theta[node] - self.theta[nbr]) % (2.0 * pi)
                    if not self.min_forward_phase < phase_drop < pi / 2:
                        continue
                if self.pay_at(node, WAVE_HOP_COST):
                    receivers.add(nbr)
                    next_bursts[wave, nbr] = replace(burst, due=burst.due + 1, ttl=burst.ttl - 1)
                    self.wave_gated_propagations += 1
        self.bursts = next_bursts
        active = {wave for wave, _ in self.bursts}
        self._burst_receivers = {wave: self._burst_receivers[wave] for wave in active}

    def advance(self, *, conserving: bool = False) -> None:
        super().advance(conserving=conserving)
        self._step_oscillators()
        self._propagate_bursts()


def run_emergent_wave_study(size: int = 512, seeds: int = 4) -> dict:
    """Compare emergent traveling waves against uncoupled oscillators and a slow planar drive."""
    arms = {
        "emergent_waves": (COUPLING_K, 0.0),
        "uncoupled_oscillators": (0.0, 0.0),
        "slow_planar_drive": (COUPLING_K, 0.85),
    }
    summary = {}
    for arm_name, (k, anesthesia) in arms.items():
        distressed_fracs = []
        wave_preps = []
        propagations = []
        coherences = []
        sent = []
        opened = []
        warning_energy = []
        max_err = 0.0
        for seed in range(seeds):
            center = size // 2 + WIDTH * 3 + 10 + (seed % 8)
            front = Front(center, center - 4 * WIDTH, radius=4, span=4, lead=10, seed=seed, occurs=True)
            body = WaveTissue(
                SheetNetwork(size, sheet_links(size)),
                1,
                False,
                physiology=Physiology(metabolism=Metabolism()),
                site=front.center,
                witness=front.source,
                channel=VesicleChannel(seed),
                intake=IntakeRule(),
                stress_coupling=DEFAULT_STRESS_COUPLING,
                wave_seed=seed + 17,
                coupling_k=k,
                anesthesia_strength=anesthesia,
            )
            sites = affected_sites(size, front)
            end = max(sites.values()) + STRESS_TICKS
            token = body.channel.release(
                body,
                front.source,
                front.center,
                ("warning", "inlet_and_work"),
                0.0,
                notice=DemandNotice(ANNOUNCED_LOAD, front.lead),
            )
            sent.append(token is not None)
            distressed = set()
            for tick in range(1, end + 1):
                body.stressed = {
                    node for node, onset in sites.items() if onset <= tick < onset + STRESS_TICKS
                }
                for node in tuple(body.prepared):
                    if node in sites and tick >= sites[node] + STRESS_TICKS:
                        body.prepared.discard(node)
                for node in sorted(body.stressed):
                    body.apply_load(node, EXERCISE_LOAD)
                    if node not in body.prepared and body.node_reserves[node] <= NODE_ALARM + 0.4:
                        if body.pay_at(node, PREPARE_COST):
                            body.prepared.add(node)
                body.advance()
                delivery = body.channel.received.pop(token, None)
                if delivery is not None and tick < front.lead:
                    body.inject_burst(
                        front.center,
                        FastBurst("shortage", front.center, ANNOUNCED_LOAD, front.lead, ttl=8),
                    )
                distressed.update(
                    node for node in body.stressed if body.node_reserves[node] < NODE_ALARM
                )
            distressed_fracs.append(len(distressed) / len(sites))
            opened.append(body.channel.accepted > 0)
            warning_energy.append(body.channel.release_energy + body.channel.unpack_energy)
            wave_preps.append(body.wave_preparations)
            propagations.append(body.wave_gated_propagations)
            coherences.append(mean(body.order_parameter_history))
            max_err = max(max_err, body.energy_error)
        summary[arm_name] = {
            "fraction_exposed_distressed": mean(distressed_fracs),
            "mean_wave_preparations": mean(wave_preps),
            "mean_wave_gated_propagations": mean(propagations),
            "mean_kuramoto_coherence": mean(coherences),
            "warning_sent_rate": mean(sent),
            "warning_opened_rate": mean(opened),
            "mean_warning_energy": mean(warning_energy),
            "max_energy_error": max_err,
        }
    return {"size": size, "seeds": seeds, "arms": summary}

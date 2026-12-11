"""Minimal bioelectric layer: membrane voltage, gap junctions and pattern memory.

A reduced, equivalent-circuit model in the spirit of Levin's bioelectric work,
built to stay cheap: two numbers per cell instead of ion concentrations on a
grid (the route BETSE takes).

Per cell i, on a fast timescale (seconds):

    dV/dt = - x_i (g_kir r(V) + g_kleak) (V - c E_K)      inward rectifier + K leak
            - g_leak (V - c E_leak)                         mixed Na/Cl leak
            - pump * a_i                                     electrogenic Na/K pump
            - g_gj sum_j w_ij (V_i - V_j)                    gap junctions
            + I_ext,i                                        wound / drug currents

r(V) closes the inward rectifier as the cell depolarizes, which is the positive
feedback that gives a single cell two stable voltages. a_i is the fraction of
the cell's ATP demand actually served (from the bioenergetic model), so a
starving pump depolarizes the cell, and c, the ion-gradient charge, runs down
toward a with a time constant of minutes. Junction openness w_ij falls when
the two voltages differ (voltage-gated connexins) and is zero when blocked.

On a slow timescale (hours to days), channel expression x_i follows voltage:
polarized cells keep their K channels and depolarized cells lose them, with a
weak genomic bias. Expression between ~0.35 and ~0.65 leaves the cell
bistable; below it only the depolarized state exists, above it only the
polarized one. So a brief disturbance flips V (short-term memory) and, if it
lasts long enough, moves x across the window and locks it in (long-term
memory).

A third per-cell number, the polarity signal s, carries the body plan between
cells. Every cell except a consolidated head makes it, heads destroy it, and it
moves only through open gap junctions, so its gradient records where the head
is. Each cell compares its own s with r, the junctional average of s around it
(range r_range). A cell clearly above that average, the tail-side end of any
coupled piece, gets a hyperpolarizing current: enough to tip a fresh, still
bistable blastema toward trunk, not enough to flip a consolidated head. A cell
cut off from its neighbours (junctions blocked) sees only itself, reads no
gradient, and defaults to head. Once a blastema has consolidated as head it
loses competence and ignores the signal, so a decision made is kept. The comparison reads direction, not level, so a
fragment from anywhere along the body finds its own front and back.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

DEPOLARIZED_MV = -35.0  # boundary used to read a cell as depolarized


@dataclass(frozen=True)
class BioParams:
    e_k: float = -90.0  # mV
    e_leak: float = -5.0  # mV, mixed Na/Cl leak reversal
    g_kir: float = 4.0  # 1/s at full expression
    g_kleak: float = 0.25  # 1/s at full expression
    g_leak: float = 1.0  # 1/s
    pump: float = 3.0  # mV/s at full ATP
    v_rect: float = -45.0  # mV, inward-rectifier closing midpoint
    k_rect: float = 6.0
    tau_gradient_s: float = 300.0  # ion-gradient run-down after the pump stops
    g_gj: float = 3.0  # 1/s per open junction
    v_gj: float = 25.0  # mV, junction closing scale for voltage difference
    x_lo: float = 0.25  # expression a depolarized cell drifts to
    x_hi: float = 0.80  # expression a polarized cell drifts to
    v_x: float = -35.0
    k_x: float = 4.0
    tau_x_h: float = 36.0  # consolidation time constant, hours
    d_x: float = 0.0  # per hour, optional junctional spread of expression (off by default)
    # Polarity signal s: made by every cell except consolidated heads (expression below
    # x_head), destroyed by heads, spread through open junctions. Its gradient is the body's
    # record of where the head is. A cell whose s exceeds the junctional average r drives a
    # hyperpolarizing current: enough to tip an uncommitted (bistable) cell, ignored by a
    # committed one (expression below x_commit).
    tau_s_h: float = 24.0  # turnover, hours
    d_s: float = 1.0  # per hour, junctional spread (range ~ sqrt(d_s * tau_s_h) cells)
    k_head_h: float = 1.0  # per hour, destruction in consolidated head cells
    x_head: float = 0.33  # expression below which a cell counts as consolidated head
    s_drive: float = 10.0  # mV/s maximum hyperpolarizing drive
    r_range: float = 6.0  # cells: reach of the junctional average the signal is compared with
    s_half: float = 1.06  # signal / local-average ratio giving half the drive
    s_hill: float = 24.0  # steepness: the drive reads the ratio as near-binary (above = tail side)
    x_commit: float = 0.40  # below this expression a cell is committed and stops responding
    dt_s: float = 0.12
    relax_steps: int = 150  # fast steps per slow tick (18 s of electrical time)


BIO = BioParams()


def grid_edges(width: int, height: int) -> np.ndarray:
    edges = []
    for y in range(height):
        for x in range(width):
            i = y * width + x
            if x + 1 < width:
                edges.append((i, i + 1))
            if y + 1 < height:
                edges.append((i, i + width))
    return np.array(edges, dtype=int)


@dataclass
class BioelectricTissue:
    n: int
    edges: np.ndarray
    p: BioParams = BIO
    v: np.ndarray = None
    x: np.ndarray = None
    s: np.ndarray = None  # gap-junction-permeant polarity signal
    r: np.ndarray = None  # junctional average of s (what each cell compares its own s with)
    c: np.ndarray = None
    bias: np.ndarray = None
    alive: np.ndarray = None
    junction: np.ndarray = None  # per-edge open fraction set by drugs/genetics (1 open, 0 blocked)
    g_leak_scale: np.ndarray = None  # per-cell leak multiplier (oncogenic channels)
    kir_scale: np.ndarray = None  # per-cell inward-rectifier multiplier (misexpression)
    x_clamp: np.ndarray = None  # NaN where expression is free
    source_scale: np.ndarray = None  # per-cell multiplier on polarity-signal production (0 = silent)
    sink_rate: np.ndarray = None  # per-cell extra polarity-signal destruction, per hour
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def __post_init__(self) -> None:
        n = self.n
        self.v = np.full(n, -70.0) if self.v is None else self.v.astype(float)
        self.x = np.full(n, self.p.x_hi) if self.x is None else self.x.astype(float)
        self.c = np.ones(n) if self.c is None else self.c
        self.s = np.zeros(n) if self.s is None else self.s.astype(float)
        self.r = self.s.copy() if self.r is None else self.r.astype(float)
        self.bias = np.zeros(n) if self.bias is None else self.bias
        self.alive = np.ones(n, dtype=bool) if self.alive is None else self.alive
        self.junction = np.ones(len(self.edges)) if self.junction is None else self.junction
        self.g_leak_scale = np.ones(n) if self.g_leak_scale is None else self.g_leak_scale
        self.kir_scale = np.ones(n) if self.kir_scale is None else self.kir_scale
        self.x_clamp = np.full(n, np.nan) if self.x_clamp is None else self.x_clamp
        self.source_scale = np.ones(n) if self.source_scale is None else self.source_scale
        self.sink_rate = np.zeros(n) if self.sink_rate is None else self.sink_rate
        self._a, self._b = self.edges[:, 0], self.edges[:, 1]

    # -- fast electrical relaxation --------------------------------------------------------
    def _open(self, v: np.ndarray) -> np.ndarray:
        live = self.alive[self._a] & self.alive[self._b]
        dv = v[self._a] - v[self._b]
        return self.junction * live * np.exp(-(dv / self.p.v_gj) ** 2)

    def membrane_current(self, v: np.ndarray, atp: np.ndarray, extra: np.ndarray) -> np.ndarray:
        p = self.p
        r = 1.0 / (1.0 + np.exp((v - p.v_rect) / p.k_rect))
        gk = self.x * (p.g_kir * self.kir_scale * r + p.g_kleak)
        return (-gk * (v - self.c * p.e_k) - p.g_leak * self.g_leak_scale * (v - self.c * p.e_leak)
                - p.pump * atp - self.signal_current() + extra)

    def signal_current(self) -> np.ndarray:
        """Hyperpolarizing current (mV/s) when a cell's signal exceeds its neighbourhood average.

        The cell reads the direction of the gradient, not its level: the tail-side end of
        any coupled piece sits above the average and is pushed toward trunk; the head-side
        end, and any cell cut off from the average (junctions blocked), is not. Cells that
        have committed as head (expression below x_commit) have lost competence and ignore it.
        """
        p = self.p
        ratio = np.clip(self.s, 0.0, None) / np.maximum(self.r, 1e-6)
        rn = ratio ** p.s_hill
        # Competence: a cell that has consolidated as head (low expression) no longer responds.
        competent = 1.0 / (1.0 + np.exp((p.x_commit - self.x) / 0.015))
        return np.where(self.alive, p.s_drive * competent * rn / (rn + p.s_half ** p.s_hill), 0.0)

    def _junction_average(self, field: np.ndarray, guess: np.ndarray) -> np.ndarray:
        """Solve (I + r_range^2 L) avg = field over open junctions (conjugate gradient)."""
        w = self.p.r_range ** 2 * self.junction * (self.alive[self._a] & self.alive[self._b])

        def apply(u):
            flux = w * (u[self._a] - u[self._b])
            return u + np.bincount(self._a, flux, self.n) - np.bincount(self._b, flux, self.n)

        u = guess.copy()
        res = field - apply(u)
        d = res.copy()
        rr = res @ res
        for _ in range(400):
            if rr < 1e-16 * max(1.0, field @ field):
                break
            ad = apply(d)
            step = rr / max(d @ ad, 1e-30)  # the operator is SPD (eigenvalues >= 1); guard anyway
            u += step * d
            res -= step * ad
            rr_new = res @ res
            d = res + (rr_new / rr) * d
            rr = rr_new
        return u

    def relax(self, atp: np.ndarray | float = 1.0, extra: np.ndarray | float = 0.0,
              steps: int | None = None, electrical_s: float | None = None) -> None:
        """Advance the fast dynamics. Membrane terms are semi-implicit, junctions explicit."""
        p = self.p
        atp = np.broadcast_to(np.asarray(atp, dtype=float), (self.n,))
        extra = np.broadcast_to(np.asarray(extra, dtype=float), (self.n,))
        steps = p.relax_steps if steps is None else steps
        dt = p.dt_s
        # Junctions are explicit: substep when strong coupling would make the step unstable.
        degree = np.bincount(np.concatenate([self._a, self._b]), minlength=self.n).max() if len(self._a) else 0
        jmax = float(self.junction.max()) if len(self.junction) else 0.0
        sub = max(1, int(np.ceil(p.g_gj * jmax * degree * dt / 0.8)))
        dt, steps = dt / sub, steps * sub
        s_current = self.signal_current()
        # Ion gradients relax toward the pump's ATP supply over minutes.
        span = steps * dt if electrical_s is None else electrical_s
        self.c = atp + (self.c - atp) * np.exp(-span / p.tau_gradient_s)
        v = self.v.copy()
        for _ in range(steps):
            r = 1.0 / (1.0 + np.exp((v - p.v_rect) / p.k_rect))
            gk = self.x * (p.g_kir * self.kir_scale * r + p.g_kleak)
            gl = p.g_leak * self.g_leak_scale
            drive = gk * self.c * p.e_k + gl * self.c * p.e_leak - p.pump * atp - s_current + extra
            w = p.g_gj * self._open(v)
            flux = w * (v[self._b] - v[self._a])
            coupling = np.bincount(self._a, flux, self.n) - np.bincount(self._b, flux, self.n)
            v = (v + dt * (drive + coupling)) / (1.0 + dt * (gk + gl))
        self.v = np.where(self.alive, v, 0.0)

    # -- slow consolidation -----------------------------------------------------------------
    def _diffuse(self, field: np.ndarray, rate_hours: float) -> np.ndarray:
        """Explicit junctional diffusion, substepped for stability."""
        w = self.junction * (self.alive[self._a] & self.alive[self._b])
        sub = max(1, int(np.ceil(rate_hours * 4.0 / 0.8)))
        k = rate_hours / sub
        for _ in range(sub):
            flux = k * w * (field[self._b] - field[self._a])
            field = (field + np.bincount(self._a, flux, self.n) - np.bincount(self._b, flux, self.n))
        return field

    def consolidate(self, hours: float = 1.0) -> None:
        p = self.p
        head = self.alive & (self.x < p.x_head)
        # Polarity signal: made by every non-head cell, turned over, destroyed in consolidated
        # heads, spread through open junctions. Exact exponential update per tick.
        source = (self.alive & ~head) * self.source_scale / p.tau_s_h
        loss = 1.0 / p.tau_s_h + head * p.k_head_h + self.sink_rate
        s_eq = source / loss
        s = s_eq + (self.s - s_eq) * np.exp(-hours * loss)
        self.s = np.where(self.alive, self._diffuse(s, p.d_s * hours), 0.0)
        self.r = np.where(self.alive, self._junction_average(self.s, self.r), 0.0)
        # Expression follows voltage: polarized cells settle high, depolarized cells low.
        target = p.x_lo + (p.x_hi - p.x_lo) / (1.0 + np.exp((self.v - p.v_x) / p.k_x)) + self.bias
        target = np.clip(target, 0.0, 1.0)
        x = self.x + (target - self.x) * (1.0 - np.exp(-hours / p.tau_x_h))
        if p.d_x > 0:
            x = self._diffuse(x, p.d_x * hours)
        x = np.clip(x, 0.0, 1.0)
        self.x = np.where(np.isnan(self.x_clamp), x, self.x_clamp)
        self.x = np.where(self.alive, self.x, 0.0)

    def step(self, hours: float = 1.0, atp: np.ndarray | float = 1.0,
             extra: np.ndarray | float = 0.0) -> None:
        self.relax(atp, extra)
        self.consolidate(hours)

    # -- read-outs ---------------------------------------------------------------------------
    @property
    def depolarized(self) -> np.ndarray:
        return self.alive & (self.v > DEPOLARIZED_MV)

    def copy(self) -> BioelectricTissue:
        clone = replace(self)
        for name in ("v", "x", "s", "r", "c", "bias", "alive", "junction", "g_leak_scale", "kir_scale", "x_clamp",
                     "source_scale", "sink_rate"):
            setattr(clone, name, getattr(self, name).copy())
        clone._a, clone._b = self._a, self._b
        return clone

    def remove(self, cells: np.ndarray) -> None:
        """Amputate: removed cells stop conducting and leave the pattern."""
        self.alive = self.alive.copy()
        self.alive[cells] = False
        self.v = np.where(self.alive, self.v, 0.0)
        self.x = np.where(self.alive, self.x, 0.0)
        self.s = np.where(self.alive, self.s, 0.0)
        self.r = np.where(self.alive, self.r, 0.0)


def stable_states(x: float, p: BioParams = BIO, atp: float = 1.0) -> list[float]:
    """Stable resting voltages of an isolated cell at expression x."""
    v = np.linspace(-100.0, 40.0, 14001)
    r = 1.0 / (1.0 + np.exp((v - p.v_rect) / p.k_rect))
    f = -x * (p.g_kir * r + p.g_kleak) * (v - atp * p.e_k) - p.g_leak * (v - atp * p.e_leak) - p.pump * atp
    idx = np.nonzero(np.diff(np.sign(f)) != 0)[0]
    return [float(v[i]) for i in idx if f[i + 1] < f[i]]

"""Constants for the minimal mathematical contract.

The design states the update laws and the components of ``g`` but leaves
several reference-rule choices open (the direction of modulation, the
numeric gates, how "sustained" deterioration is accumulated). Those choices
are named here and in the README so later stages can replace them without
guessing.
"""

from __future__ import annotations

import numpy as np

# --- modulatory state g -------------------------------------------------
# g = (channel weights w_c, plasticity eta, planning depth H, policy temperature tau)
W_INTERO = 0
W_CONTACT = 1
W_MESSAGE = 2
ETA = 3
H_PLAN = 4
TAU = 5
N_G = 6
N_CHANNELS = 3
CHANNEL_NAMES = ("interoception", "contact", "message")

G_MIN = np.array([0.05, 0.05, 0.05, 0.05, 1.0, 0.05], dtype=float)
G_MAX = np.array([1.00, 1.00, 1.00, 1.00, 6.0, 2.00], dtype=float)
G_REST = np.array([1.00, 1.00, 1.00, 0.35, 1.0, 0.30], dtype=float)

# Leaky pull toward f(...). Large enough that a short episode moves g,
# small enough that one tick cannot slam a component into its bound.
KAPPA = 0.50

# Deterioration trace. The contract's f takes ΔD (the revision in predicted
# risk). "Sustained" is implemented as: positive ΔD raises a trace, a later
# negative ΔD decays it, and a zero ΔD holds it. A forecast that got worse
# and then merely stayed bad does not immediately forget that it got worse.
DELTA_D_SCALE = 0.08
DETERIORATION_KEEP = 0.30

# How far planning depth moves when the deterioration trace is saturated.
# Target H = clip(H_REST + H_GAIN * deterioration, H_MIN, H_MAX).
H_GAIN = 5.0

# --- viability ----------------------------------------------------------
E_MIN_VIABLE = 8.0
E_MAX_VIABLE = 160.0
T_MIN_VIABLE = 0.0
T_MAX_VIABLE = 100.0
T_AMBIENT = 30.0

BASAL_COST = 0.40
HEAT_FRACTION = 0.35
DISSIPATION = 0.12
HEAT_EXCHANGE = 0.08
MAX_UPTAKE = 5.0

# Urgency D is evaluated on this fixed monitor horizon. Planning depth is a
# separate component of g and sets how far a candidate action is rolled out.
# See the README for why these are not the same number.
MONITOR_HORIZON = 4
MONITOR_SHARPNESS = 2.5

HIGH_URGENCY = 0.55
# Welfare: cap high-urgency ticks per episode. The simulator drops an
# environmental heat leak once any unit reaches this count.
DEFAULT_DISTRESS_CAP = 12

# --- actions and prices -------------------------------------------------
ACTION_COST = {
    "rest": 0.10,
    "move": 1.20,
    "probe_int": 0.90,
    "probe_ext": 4.80,
    "probe_precise": 4.80,
    "request_remote": 4.80,  # overwritten by hop cost when a path is known
    "probe_both": 5.70,  # probe_int + probe_ext; remote variant is recomputed
    "detour": 1.60,
    "repair": 1.60,
    "diagnose": 0.20,
    "draw": 0.05,
}

COMM_COST_PER_HOP = 1.60
RELAY_HANDLING = 0.15
MOVE_COST = 1.20

# Utility of bodily failure, in the same units as task reward.
BREACH_PENALTY = 30.0
# Spends that stay viable still cost more as the cushion over the floor shrinks.
COST_WEIGHT = 0.05
SCARCITY_K = 5.0
WRONG_WASTE = 1.0

# Motor rollout.
PROGRESS_BONUS = 0.45
RISK_WEIGHT = 6.0
RISK_SCALE = 1.6
TRAP_PENALTY = 20.0
TRAP_STEP = 3

# --- inference gates ----------------------------------------------------
# A cause is "resolved" when its posterior reaches this value.
# 0.75 sits above every single-view observation in the complementary table
# and below the modal two-view posterior. See bayes.py.
RESOLVE_THRESHOLD = 0.75
# Flag an observation whose marginal likelihood under the known causes
# falls below this, even if the posterior mode among those causes is sharp.
RESIDUAL_THRESHOLD = 0.05

# Known-cause prior. Neither is a real alternative the table was given;
# it is not a stand-in for a novel mechanism.
PRIOR = np.array([0.45, 0.45, 0.10], dtype=float)

# Sensing noise. This is expected uncertainty: noise the unit already models.
SIGMA_E = 0.35
SIGMA_T = 0.35
CONTACT_FLIP = 0.0
SIGMA_REF = 1.0

# Lattice geometry for stage B: 2 x 4.
LATTICE_ROWS = 2
LATTICE_COLS = 4
LATTICE_N = LATTICE_ROWS * LATTICE_COLS
WINDOW_CELL = 3
ACTOR_ID = 0
SENSOR_ID = 3


def planning_depth(g: np.ndarray) -> int:
    """Integer rollout depth from the continuous planning component of g."""
    h = float(g[H_PLAN])
    depth = int(np.floor(h + 1e-9))
    return int(max(1, min(int(G_MAX[H_PLAN]), depth)))


def entropy_bits(p: np.ndarray) -> float:
    q = np.asarray(p, dtype=float)
    q = q[q > 0.0]
    if q.size == 0:
        return 0.0
    return float(-(q * np.log2(q)).sum())

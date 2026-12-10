"""Vectorized bioenergetic service for whole tissues, from tables of the single-cell model.

A tissue study with dozens of cells over hundreds of ticks cannot afford a full
MitoCell solve per cell per tick. This module tabulates the calibrated
single-cell model once: for each mitochondrial mass m and ATP demand x it
stores the ATP actually served and the glucose burned (oxidative plus
glycolytic). A tick then inverts those tables per cell to serve essential work
first and optional work from what the fuel budget allows.

Units: x = 1 is the reference cell's essential ATP demand. Fuel is scaled so
that the reference cell (m = 1) serving x = 1 burns exactly `essential_fuel`,
which keeps the 1:1 fuel-to-service bookkeeping of the older studies at the
reference point. Away from it, the physiology decides: a cell with few
mitochondria hits its capacity and leans on glycolysis (15x less ATP per
glucose), and every cell pays proton-leak fuel even at zero demand.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .bioenergetics import PARAMS, MitoCell

MASSES = np.linspace(0.0, 2.0, 81)
LOADS = np.linspace(0.0, 3.2, 129)


@lru_cache(maxsize=4)
def _tables(glucose_scale: float = 3.0) -> tuple[np.ndarray, np.ndarray, float]:
    demand_unit = PARAMS.basal_demand / 1.22
    glucose = glucose_scale * PARAMS.glucose_normal
    served = np.zeros((len(MASSES), len(LOADS)))
    burned = np.zeros_like(served)
    for i, m in enumerate(MASSES):
        cell = MitoCell.make(mass=max(m, 1e-9))
        for j, x in enumerate(LOADS):
            r = cell.energetics(glucose, x * demand_unit)
            served[i, j] = (r.essential + r.optional) / demand_unit
            burned[i, j] = r.glucose_oxidized + r.glucose_glycolysed
    # Monotone envelopes (the solver is monotone up to round-off).
    served = np.maximum.accumulate(served, axis=1)
    burned = np.maximum.accumulate(burned, axis=1)
    reference = float(np.interp(1.0, LOADS, burned[np.searchsorted(MASSES, 1.0)]))
    return served, burned / reference, reference


class TissueEnergetics:
    """Serve essential then optional work for many cells at once."""

    def __init__(self, essential_fuel: float, optional_fuel: float):
        self.essential_fuel = essential_fuel
        self.optional_units = optional_fuel / essential_fuel
        self.served, self.fuel, _ = _tables()

    def _rows(self, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = np.clip(mass, MASSES[0], MASSES[-1])
        pos = np.interp(m, MASSES, np.arange(len(MASSES)))
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, len(MASSES) - 1)
        w = (pos - lo)[:, None]
        return ((1 - w) * self.served[lo] + w * self.served[hi],
                (1 - w) * self.fuel[lo] + w * self.fuel[hi])

    @staticmethod
    def _at(rows: np.ndarray, x: np.ndarray) -> np.ndarray:
        pos = np.interp(x, LOADS, np.arange(len(LOADS)))
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, len(LOADS) - 1)
        w = pos - lo
        idx = np.arange(rows.shape[0])
        return (1 - w) * rows[idx, lo] + w * rows[idx, hi]

    @staticmethod
    def _invert(rows: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Largest load whose fuel stays within target (rows nondecreasing)."""
        below = (rows <= target[:, None]).sum(axis=1) - 1
        lo = np.clip(below, 0, rows.shape[1] - 1)
        hi = np.minimum(lo + 1, rows.shape[1] - 1)
        idx = np.arange(rows.shape[0])
        f_lo, f_hi = rows[idx, lo], rows[idx, hi]
        w = np.where(f_hi > f_lo, (target - f_lo) / np.maximum(f_hi - f_lo, 1e-300), 0.0)
        x = LOADS[lo] + np.clip(w, 0.0, 1.0) * (LOADS[hi] - LOADS[lo])
        return np.where(below < 0, 0.0, x)

    def serve(self, mass: np.ndarray, stock: np.ndarray, reserve: np.ndarray, *,
              optional_scale: np.ndarray | float = 1.0) -> dict[str, np.ndarray]:
        """Return essential and optional service and the fuel each burns, in study fuel units."""
        e = self.essential_fuel
        served_rows, fuel_rows = self._rows(mass)
        units = np.maximum(stock, 0.0) / e
        n = len(mass)
        x_e = np.ones(n)
        f_e = self._at(fuel_rows, x_e)
        short = f_e > units
        x_e = np.where(short, np.minimum(1.0, self._invert(fuel_rows, units)), x_e)
        f_e = np.where(short, units, f_e)
        s_e = self._at(served_rows, x_e)
        budget = np.maximum(units - f_e - np.maximum(reserve, 0.0) / e, 0.0)
        x_cap = self._invert(fuel_rows, f_e + budget)
        x_t = np.minimum(x_e + self.optional_units * optional_scale, np.maximum(x_cap, x_e))
        x_t = np.where(short, x_e, x_t)
        s_t = self._at(served_rows, x_t)
        f_t = np.where(short, f_e, np.maximum(self._at(fuel_rows, x_t), f_e))
        return {"essential": e * s_e, "optional": e * np.maximum(s_t - s_e, 0.0),
                "fuel_essential": e * f_e, "fuel_optional": e * (f_t - f_e)}

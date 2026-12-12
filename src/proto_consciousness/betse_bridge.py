"""Option C Hybrid Bridge: BETSE-calibrated surrogate + live BETSE 1.5 co-simulation.

Connects `proto-consciousness` to BETSE 1.5 without forking BETSE:
1. Surrogate verification (`verify_surrogate_vs_betse`): compares `BIO` and `BIO_BETSE`
   against BETSE 1.5 cross-check measurements (electrogenic pump block + extracellular
   voltage spread across coupled vs. insular patches).
2. Live co-simulation (`BetseTissueBridge`, `run_live_betse_cosim`): attaches a
   `SimCallbacksBC` controller directly to BETSE's `SimRunner` inner loop so
   `TissueEnergetics` and conserved-fuel rescue modulate `sim.NaKATP_block` and
   `sim.gj_block` live while BETSE solves full Nernst-Planck electrodiffusion.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Callable

import numpy as np

from . import bioelectric_study as bs
from .bioelectric import BIO, BIO_BETSE, BioParams, BioelectricTissue, grid_edges
from .bioenergetic_tissue import TissueEnergetics


def _ensure_fast_tables() -> None:
    cache_path = Path("/tmp/bioenergetic_tables.npz")
    if cache_path.exists():
        import proto_consciousness.bioenergetic_tissue as bt
        d = np.load(cache_path)
        tup = (d["served"], d["fuel"], float(d["ref"][0]))
        bt._tables = lambda glucose_scale=3.0: tup


_ensure_fast_tables()


# ---------------------------------------------------------------------------
# Part 1: Surrogate verification against BETSE 1.5 cross-check JSON
# ---------------------------------------------------------------------------

def _pump_block_curve(p: BioParams) -> dict[str, float]:
    t = BioelectricTissue(4, grid_edges(2, 2), p, v=np.full(4, -66.0), x=np.full(4, p.x_hi))
    t.relax(1.0, electrical_s=20.0, steps=200)
    v_pre = float(t.v.mean())
    t.relax(0.0, electrical_s=5.0, steps=100)
    v_5s = float(t.v.mean())
    t.relax(0.0, electrical_s=235.0, steps=400)
    v_240s = float(t.v.mean())
    t.relax(1.0, electrical_s=10.0, steps=200)
    v_unblock = float(t.v.mean())
    return {
        "pre_mV": round(v_pre, 2),
        "block_5s_mV": round(v_5s, 2),
        "block_240s_mV": round(v_240s, 2),
        "unblock_10s_mV": round(v_unblock, 2),
        "immediate_jump_mV": round(v_5s - v_pre, 2),
        "slow_drift_mV": round(v_240s - v_5s, 2),
    }


def _patch_decay_curve(p: BioParams, *, insular: bool) -> dict[str, float]:
    w, h = 16, 16
    n = w * h
    t = BioelectricTissue(n, grid_edges(w, h), p, v=np.full(n, -66.0), x=np.full(n, p.x_hi))
    ys, xs = np.divmod(np.arange(n), w)
    dist = np.hypot(xs - 7.5, ys - 7.5)
    patch = dist <= 1.6  # ~9 cells, matching BETSE's 9-cell spot
    if insular:
        touch = patch[t._a] | patch[t._b]
        t.junction[touch] = 0.0
    # Hold patch depolarized near +27.6 mV using a strong depolarizing clamp current
    t.g_leak_scale[patch] = 20.0
    extra = np.where(patch, 700.0, 0.0)
    t.relax(1.0, extra=extra, electrical_s=30.0, steps=400)
    return {
        "patch_mV": round(float(t.v[patch].mean()), 2),
        "ring1_mV": round(float(t.v[(dist > 1.6) & (dist <= 2.5)].mean()), 2),
        "ring2_mV": round(float(t.v[(dist > 2.5) & (dist <= 3.6)].mean()), 2),
        "ring3_mV": round(float(t.v[(dist > 3.6) & (dist <= 4.8)].mean()), 2),
        "far_mV": round(float(t.v[dist > 6.0].mean()), 2),
    }


def verify_surrogate_vs_betse(crosscheck_path: Path | None = None) -> dict:
    """Compare BIO (original) and BIO_BETSE (calibrated surrogate) against BETSE 1.5 data."""
    if crosscheck_path is None:
        crosscheck_path = Path(__file__).resolve().parents[2] / "docs/experiments/bioelectric-betse-crosscheck.json"
    ref = json.loads(crosscheck_path.read_text())
    pb = ref["pump_block"]["series_mV"]
    betse_pb = {
        "pre_mV": round(pb[0][1], 2),
        "block_5s_mV": round(pb[2][1], 2),
        "block_240s_mV": round(pb[-11][1], 2),
        "unblock_10s_mV": round(pb[-9][1], 2),
        "immediate_jump_mV": round(pb[2][1] - pb[0][1], 2),
        "slow_drift_mV": round(pb[-11][1] - pb[2][1], 2),
    }
    betse_patch_c = ref["patch"]["coupled"]
    betse_patch_i = ref["patch"]["insular"]

    bio_pb = _pump_block_curve(BIO)
    betse_surr_pb = _pump_block_curve(BIO_BETSE)
    bio_pc = _patch_decay_curve(BIO, insular=False)
    bio_pi = _patch_decay_curve(BIO, insular=True)
    surr_pc = _patch_decay_curve(BIO_BETSE, insular=False)
    surr_pi = _patch_decay_curve(BIO_BETSE, insular=True)

    pb_err_bio = abs(bio_pb["immediate_jump_mV"] - betse_pb["immediate_jump_mV"])
    pb_err_surr = abs(betse_surr_pb["immediate_jump_mV"] - betse_pb["immediate_jump_mV"])
    insular_shift_bio = bio_pi["ring1_mV"] - bio_pi["far_mV"]
    insular_shift_surr = surr_pi["ring1_mV"] - surr_pi["far_mV"]

    return {
        "betse_reference": {
            "pump_block": betse_pb,
            "patch_coupled_ring1_mV": round(betse_patch_c["rings"]["10-15 um"]["mean_mV"], 2),
            "patch_insular_ring1_mV": round(betse_patch_i["rings"]["10-15 um"]["mean_mV"], 2),
            "patch_far_mV": round(betse_patch_i["rings"]["45-80 um"]["mean_mV"], 2),
        },
        "BIO_original": {"pump_block": bio_pb, "patch_coupled": bio_pc, "patch_insular": bio_pi},
        "BIO_BETSE_surrogate": {"pump_block": betse_surr_pb, "patch_coupled": surr_pc, "patch_insular": surr_pi},
        "checks": {
            "pump_jump_error_reduced": bool(pb_err_surr < pb_err_bio * 0.25),
            "pump_jump_err_BIO_mV": round(pb_err_bio, 2),
            "pump_jump_err_BIO_BETSE_mV": round(pb_err_surr, 2),
            "insular_spread_zero_in_BIO": bool(abs(insular_shift_bio) < 0.1),
            "insular_spread_present_in_BIO_BETSE": bool(insular_shift_surr > 5.0),
            "insular_ring1_shift_BIO_BETSE_mV": round(insular_shift_surr, 2),
        },
    }


# ---------------------------------------------------------------------------
# Part 2: Live BETSE 1.5 Co-Simulation Bridge (zero-fork callback plugin)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BetseBridgeConfig:
    world_size_m: float = 8.0e-5   # ~64 cells (matches betse_crosscheck.py)
    init_time_s: float = 15.0
    sim_time_s: float = 20.0
    dt_s: float = 0.01
    sampling_rate_s: float = 1.0
    kir_max_dm: float = 5.0e-17


def _prepare_betse_run_dir(work_dir: Path, cfg: BetseBridgeConfig) -> Path:
    """Create a headless BETSE config in work_dir using betse CLI + ruamel.yaml."""

    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / "sim_config.yaml"
    if not cfg_path.exists():
        env = dict(os.environ, MPLBACKEND="Agg")
        subprocess.run(
            ["betse", "--headless", "config", str(cfg_path)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    from ruamel.yaml import YAML
    yaml = YAML()
    conf = yaml.load(cfg_path.read_text())
    conf["world options"]["world size"] = cfg.world_size_m
    conf["general network"]["implement network"] = True
    conf["general network"]["biomolecules"] = []
    conf["general network"]["channels"] = [{
        "name": "Kir",
        "channel class": "K",
        "channel type": "Kir2p1",
        "max Dm": cfg.kir_max_dm,
        "apply to": "all",
        "init active": True,
    }]
    conf["gene regulatory network settings"]["gene regulatory network simulated"] = False
    conf["tissue profile definition"]["tissue"]["default"]["diffusion constants"]["Dm_K"] = 5e-19
    conf["tissue profile definition"]["tissue"]["default"]["diffusion constants"]["Dm_Na"] = 1e-18
    conf["tissue profile definition"]["tissue"]["profiles"] = [{"name": "All", "insular": False, "diffusion constants": {"Dm_Na": 1e-18, "Dm_K": 5e-19, "Dm_Cl": 1e-18, "Dm_Ca": 1e-18, "Dm_M": 1e-18, "Dm_P": 0.0}, "cell targets": {"type": "all", "color": "ff0000", "image": "geo/circle/spot_3.png", "indices": [0], "percent": 50}}]
    conf["init time settings"]["total time"] = cfg.init_time_s
    conf["init time settings"]["time step"] = cfg.dt_s
    conf["init time settings"]["sampling rate"] = cfg.sampling_rate_s
    conf["sim time settings"]["total time"] = cfg.sim_time_s
    conf["sim time settings"]["time step"] = cfg.dt_s
    conf["sim time settings"]["sampling rate"] = cfg.sampling_rate_s
    conf["results options"]["while solving"]["animations"]["show"] = False
    conf["results options"]["while solving"]["animations"]["save"] = False
    conf["results options"]["after solving"]["csvs"]["save"] = False
    if "cutting event" in conf:
        conf["cutting event"]["event happens"] = False
    if "change Na mem" in conf:
        conf["change Na mem"]["event happens"] = False
    with cfg_path.open("w") as fh:
        yaml.dump(conf, fh)
    return cfg_path


def _install_clean_gj_gate(self_sim, phase, p, sim_ref: dict) -> None:
    """Track the unblocked Harris (1983) voltage gate g_v in ``sim_ref["gj_vgate"]`` and set
    sim.gjopen = sim.gj_block * g_v. This avoids the BETSE 1.5 Gap_Junction.run() quirk that
    multiplies gjopen by gj_block in place on every dt substep (which crushes gjopen toward
    ~0.01 whenever gj_block < 1). No-op unless voltage-sensitive junctions are enabled."""
    if not (p.v_sensitive_gj and hasattr(self_sim, "gj_funk")):
        return
    gj_f = self_sim.gj_funk
    sim_ref["gj_vgate"] = np.ones(len(phase.cells.mem_i), dtype=float)

    def _clean_gj_run(s, c, par):
        v1 = 1.0e3 * np.abs(s.vgj)
        gj_f.alpha = gj_f.lamb * np.exp(-gj_f.A1 * (v1 - par.gj_vthresh))
        beta = gj_f.lamb * np.exp(gj_f.A2 * (v1 - par.gj_vthresh))
        gj_f.beta = beta / (1.0 + 50.0 * beta)
        dt_ms = par.dt * 1e3
        gv = sim_ref["gj_vgate"]
        gv = (gv + dt_ms * (gj_f.alpha + gj_f.beta * par.gj_min)) / (
            1.0 + gj_f.alpha * dt_ms + gj_f.beta * dt_ms
        )
        sim_ref["gj_vgate"] = gv
        s.gjopen = s.gj_block * gv

    gj_f.run = _clean_gj_run


def run_live_betse_cosim(
    arm: str = "focal_brownout",
    cfg: BetseBridgeConfig = BetseBridgeConfig(),
    work_root: Path | None = None,
) -> dict:
    """Run a live headless BETSE 1.5 simulation coupled to proto-consciousness energetics.

    Arms:
    - `control`: ample fuel everywhere; Na/K pumps stay at 1.0.
    - `focal_brownout`: left 25% of cells suffer a 98% fuel knockout at t >= 5 s;
      TissueEnergetics starves sim.NaKATP_block live and BETSE computes real
      Nernst-Planck depolarization + extracellular voltage spread.
    - `brownout_with_fuel_rescue`: same focal brownout, but a conserved-fuel rescue
      controller transfers surplus fuel from healthy cells to starving lesion cells
      (exact conservation: ledger_error < 1e-12), keeping pumps powered and Vmem polarized.
    """
    assert arm in ("control", "focal_brownout", "brownout_with_fuel_rescue")
    from betse.science.parameters import Parameters
    from betse.science.phase.phasecallbacks import SimCallbacksBC
    from betse.science.simrunner import SimRunner

    t0 = time.perf_counter()
    tmp_ctx = tempfile.TemporaryDirectory(prefix="betse_bridge_") if work_root is None else None
    run_dir = Path(tmp_ctx.name) / arm if tmp_ctx is not None else (work_root / arm)

    try:
        cfg_path = _prepare_betse_run_dir(run_dir, cfg)
        p = Parameters.make(str(cfg_path))
        runner = SimRunner(p)
        runner.seed()
        init_phase = runner.init()

        n_cells = int(len(init_phase.cells.cell_i))
        centres_um = init_phase.cells.cell_centres * 1e6
        xs = centres_um[:, 0]
        x_cut = float(np.quantile(xs, 0.25))
        lesion_mask = xs <= x_cut
        neighbor_mask = (xs > x_cut) & (xs <= float(np.quantile(xs, 0.50)))
        far_mask = xs > float(np.quantile(xs, 0.75))

        energy = TissueEnergetics(bs.ESSENTIAL, bs.OPTIONAL)
        mito = np.ones(n_cells, dtype=float)
        fuel_stock = np.full(n_cells, bs.NORMAL_FUEL, dtype=float)

        history = []
        max_ledger_err = 0.0
        step_counter = {"k": 0}
        sim_ref = {"sim": None, "cells": None}

        # Attach live callback to SimRunner.sim() via SimCallbacksBC
        class _ProtoCallback(SimCallbacksBC):
            def progressed_next(self) -> None:
                sim = sim_ref["sim"]
                cells = sim_ref["cells"]
                if sim is None or cells is None:
                    return
                k = step_counter["k"]
                step_counter["k"] += 1
                t_now = float(k * cfg.sampling_rate_s)

                # Per-tick fuel supply (knockout on lesion cells for t >= 5 s)
                inflow = np.full(n_cells, bs.NORMAL_FUEL, dtype=float)
                if arm in ("focal_brownout", "brownout_with_fuel_rescue") and t_now >= 5.0:
                    inflow[lesion_mask] = bs.NORMAL_FUEL * 0.02

                # Conserved-fuel transfer from healthy donors to starving lesion cells
                pre_sum = float(inflow.sum())
                if arm == "brownout_with_fuel_rescue" and t_now >= 5.0:
                    need = np.maximum(0.0, bs.ESSENTIAL * 1.25 - inflow) * lesion_mask
                    total_need = float(need.sum())
                    surplus = np.maximum(0.0, inflow - bs.ESSENTIAL * 1.15) * (~lesion_mask)
                    total_surplus = float(surplus.sum())
                    if total_need > 0.0 and total_surplus > 0.0:
                        transfer = min(total_need, total_surplus)
                        inflow = inflow - surplus * (transfer / total_surplus) + need * (transfer / total_need)
                post_sum = float(inflow.sum())
                nonlocal max_ledger_err
                max_ledger_err = max(max_ledger_err, abs(pre_sum - post_sum))

                # Serve essential ATP via TissueEnergetics -> Na/K pump power [0, 1]
                out = energy.serve(mito, inflow, np.zeros(n_cells))
                ess_frac = np.clip(out["essential"] / bs.ESSENTIAL, 0.0, 1.0)
                atp_pump = np.clip(ess_frac / bs.PUMP_SHARE, 0.0, 1.0)

                # Write live pump power directly onto BETSE's per-membrane NaKATP_block
                sim.NaKATP_block = atp_pump[cells.mem_to_cells].astype(float)

                # Read live BETSE membrane voltages (mV)
                vm_mv = sim.vm_ave * 1e3
                history.append({
                    "t_s": round(t_now, 2),
                    "lesion_vm_mV": round(float(vm_mv[lesion_mask].mean()), 2),
                    "neighbor_vm_mV": round(float(vm_mv[neighbor_mask].mean()), 2),
                    "far_vm_mV": round(float(vm_mv[far_mask].mean()), 2),
                    "lesion_pump": round(float(atp_pump[lesion_mask].mean()), 3),
                })

        cb = _ProtoCallback()
        sim_runner = SimRunner(p, callbacks=cb)

        # Hook into Simulator.init_dynamics to capture live (sim, cells) without forking BETSE
        from betse.science.sim import Simulator
        orig_init_dyn = Simulator.init_dynamics

        def _wrapped_init_dyn(self_sim, phase):
            Simulator.init_dynamics = orig_init_dyn
            orig_init_dyn(self_sim, phase)
            sim_ref["sim"] = self_sim
            sim_ref["cells"] = phase.cells
            _install_clean_gj_gate(self_sim, phase, p, sim_ref)

        Simulator.init_dynamics = _wrapped_init_dyn
        orig_pickle = Simulator._pickle_phase
        Simulator._pickle_phase = lambda self_sim, phase: None
        try:
            sim_phase = sim_runner.sim()
        finally:
            Simulator.init_dynamics = orig_init_dyn
            Simulator._pickle_phase = orig_pickle

        vm_final = sim_phase.sim.vm_ave * 1e3
        return {
            "arm": arm,
            "n_cells": n_cells,
            "lesion_cells": int(lesion_mask.sum()),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "max_ledger_error": float(max_ledger_err),
            "final": {
                "lesion_vm_mV": round(float(vm_final[lesion_mask].mean()), 2),
                "neighbor_vm_mV": round(float(vm_final[neighbor_mask].mean()), 2),
                "far_vm_mV": round(float(vm_final[far_mask].mean()), 2),
            },
            "history": history,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_hybrid_study(work_root: Path | None = None) -> dict:
    t0 = time.perf_counter()
    surrogate = verify_surrogate_vs_betse()
    live_arms = {
        arm: run_live_betse_cosim(arm=arm, work_root=work_root)
        for arm in ("control", "focal_brownout", "brownout_with_fuel_rescue")
    }
    ctrl_v = live_arms["control"]["final"]["lesion_vm_mV"]
    brown_v = live_arms["focal_brownout"]["final"]["lesion_vm_mV"]
    rescue_v = live_arms["brownout_with_fuel_rescue"]["final"]["lesion_vm_mV"]
    brown_nb = live_arms["focal_brownout"]["final"]["neighbor_vm_mV"]
    ctrl_nb = live_arms["control"]["final"]["neighbor_vm_mV"]

    live_checks = {
        "brownout_depolarizes_lesion_in_BETSE": bool(brown_v - ctrl_v > 15.0),
        "lesion_depol_mV": round(brown_v - ctrl_v, 2),
        "extracellular_spread_to_neighbors_mV": round(brown_nb - ctrl_nb, 2),
        "fuel_rescue_restores_polarization_in_BETSE": bool(brown_v - rescue_v > 15.0),
        "rescue_gain_mV": round(brown_v - rescue_v, 2),
        "max_ledger_error": max(a["max_ledger_error"] for a in live_arms.values()),
    }
    return {
        "study": "betse_hybrid_bridge",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "surrogate_verification": surrogate,
        "live_betse_cosim": live_arms,
        "live_checks": live_checks,
    }




# ---------------------------------------------------------------------------
# Part 3: Live BETSE 1.5 Plastic Gap-Junction Compartments (Suite 3b analogue)
# ---------------------------------------------------------------------------

PLASTIC_GJ_ARMS = ("none", "uniform", "plastic", "bio_gated")


def run_plastic_gj_betse_arm(
    arm: str,
    cfg: BetseBridgeConfig = BetseBridgeConfig(sim_time_s=24.0),
    work_root: Path | None = None,
) -> dict:
    """Test plastic gap-junction compartments live on a 68-cell BETSE Voronoi cluster.

    Local cell-to-cell fuel diffusion runs over the actual BETSE Voronoi neighbor graph
    with exact fuel conservation (ledger_error < 1e-12). Arms:
    - `none`: GJ conductance = 0.0 (no rescue sharing).
    - `uniform`: static GJ conductance = 0.25 everywhere.
    - `plastic`: deficit-gradient plasticity upregulates GJ conductance at the lesion
      boundary (0.15 -> 1.0) and writes live `sim.gj_block`.
    - `bio_gated`: same plastic rule multiplied by BETSE's live voltage-gated connexin
      open fraction (`sim.gjopen`, with `v_sensitive_gj = True`, `gj_vthresh = 20 mV`).
    """
    assert arm in PLASTIC_GJ_ARMS
    from betse.science.parameters import Parameters
    from betse.science.phase.phasecallbacks import SimCallbacksBC
    from betse.science.sim import Simulator
    from betse.science.simrunner import SimRunner
    from ruamel.yaml import YAML

    t0 = time.perf_counter()
    tmp_ctx = tempfile.TemporaryDirectory(prefix="betse_pgj_") if work_root is None else None
    run_dir = Path(tmp_ctx.name) / arm if tmp_ctx is not None else (work_root / arm)

    try:
        cfg_path = _prepare_betse_run_dir(run_dir, cfg)
        p = Parameters.make(str(cfg_path))
        # Explicitly configure Harris (1983) voltage-sensitive GJ gating only for bio_gated
        p.v_sensitive_gj = (arm == "bio_gated")
        p.gj_vthresh = 15.0
        runner = SimRunner(p)
        runner.seed()
        init_phase = runner.init()

        cells = init_phase.cells
        n_cells = int(len(cells.cell_i))
        n_mems = int(len(cells.mem_i))
        centres_um = cells.cell_centres * 1e6
        xs = centres_um[:, 0]
        x_cut = float(np.quantile(xs, 0.25))
        lesion_mask = xs <= x_cut
        neighbor_mask = (xs > x_cut) & (xs <= float(np.quantile(xs, 0.50)))

        # Build undirected Voronoi cell-cell edge list and membrane-to-edge map
        m_cell_a = cells.mem_to_cells[cells.mem_i]
        m_cell_b = cells.mem_to_cells[cells.nn_i]
        is_gj_mem = m_cell_a != m_cell_b
        edge_dict: dict[tuple[int, int], list[int]] = {}
        for mi in np.nonzero(is_gj_mem)[0]:
            ca, cb = int(m_cell_a[mi]), int(m_cell_b[mi])
            key = (min(ca, cb), max(ca, cb))
            edge_dict.setdefault(key, []).append(int(mi))
        edge_pairs = list(edge_dict.keys())
        e_a = np.array([k[0] for k in edge_pairs], dtype=int)
        e_b = np.array([k[1] for k in edge_pairs], dtype=int)
        e_mems = [edge_dict[k] for k in edge_pairs]
        n_edges = len(edge_pairs)
        boundary_edges = lesion_mask[e_a] ^ lesion_mask[e_b]

        energy = TissueEnergetics(bs.ESSENTIAL, bs.OPTIONAL)
        mito = np.ones(n_cells, dtype=float)
        fuel = np.full(n_cells, bs.NORMAL_FUEL, dtype=float)

        init_w = 0.0 if arm == "none" else (0.25 if arm == "uniform" else 0.15)
        w_edge = np.full(n_edges, init_w, dtype=float)

        history = []
        max_ledger_err = 0.0
        total_ess_lesion = 0.0
        post_ticks = 0
        step_counter = {"k": 0}
        sim_ref = {"sim": None, "cells": None}

        class _PlasticGJCallback(SimCallbacksBC):
            def progressed_next(self) -> None:
                nonlocal fuel, w_edge, max_ledger_err, total_ess_lesion, post_ticks
                sim = sim_ref["sim"]
                c_live = sim_ref["cells"]
                if sim is None or c_live is None:
                    return
                k = step_counter["k"]
                step_counter["k"] += 1
                t_now = float(k * cfg.sampling_rate_s)

                # Replenish per-tick fuel inflow (95% knockout in focal lesion for t >= 4 s)
                inflow = np.full(n_cells, bs.NORMAL_FUEL, dtype=float)
                if t_now >= 4.0:
                    inflow[lesion_mask] = bs.NORMAL_FUEL * 0.05
                fuel = 0.35 * fuel + 0.65 * inflow

                # Read pure Harris (1983) voltage-gated open fraction g_v (unblocked) per edge
                gv_live = np.ones(n_edges, dtype=float)
                gv_arr = sim_ref.get("gj_vgate")
                if arm == "bio_gated" and gv_arr is not None and len(gv_arr) == n_mems:
                    for ei, mis in enumerate(e_mems):
                        gv_live[ei] = float(np.mean(gv_arr[mis]))

                # Effective conductance for fuel transport (w_edge * voltage_gate)
                eff_w = w_edge * gv_live if arm == "bio_gated" else w_edge

                # Conserved local diffusive fuel transfer over Voronoi graph (5 substeps)
                pre_sum = float(fuel.sum())
                for _ in range(5):
                    flux = 0.14 * eff_w * (fuel[e_b] - fuel[e_a])
                    fuel = fuel + np.bincount(e_a, flux, n_cells) - np.bincount(e_b, flux, n_cells)
                post_sum = float(fuel.sum())
                max_ledger_err = max(max_ledger_err, abs(pre_sum - post_sum))

                # Serve essential ATP via TissueEnergetics -> BETSE Na/K pump power
                out = energy.serve(mito, fuel, np.zeros(n_cells))
                ess_frac = np.clip(out["essential"] / bs.ESSENTIAL, 0.0, 1.0)
                atp_pump = np.clip(ess_frac / bs.PUMP_SHARE, 0.0, 1.0)
                deficit = 1.0 - ess_frac

                # Plastic GJ update on gradient-bridging edges (plastic & bio_gated)
                if arm in ("plastic", "bio_gated"):
                    grad = np.abs(deficit[e_a] - deficit[e_b])
                    w_edge = np.clip(w_edge + 0.55 * grad - 0.04 * (w_edge - 0.10), 0.05, 1.0)

                # Write live pump power and GJ block back to BETSE
                sim.NaKATP_block = atp_pump[c_live.mem_to_cells].astype(float)
                gj_block_mem = np.zeros(n_mems, dtype=float)
                for ei, mis in enumerate(e_mems):
                    gj_block_mem[mis] = w_edge[ei]
                sim.gj_block = gj_block_mem

                vm_mv = sim.vm_ave * 1e3
                if t_now >= 4.0:
                    total_ess_lesion += float(ess_frac[lesion_mask].mean())
                    post_ticks += 1

                history.append({
                    "t_s": round(t_now, 2),
                    "lesion_vm_mV": round(float(vm_mv[lesion_mask].mean()), 2),
                    "neighbor_vm_mV": round(float(vm_mv[neighbor_mask].mean()), 2),
                    "lesion_ess_frac": round(float(ess_frac[lesion_mask].mean()), 3),
                    "lesion_pump": round(float(atp_pump[lesion_mask].mean()), 3),
                    "boundary_w": round(float(w_edge[boundary_edges].mean()), 3),
                    "boundary_eff_w": round(float(eff_w[boundary_edges].mean()), 3),
                    "boundary_vgate": round(float(gv_live[boundary_edges].mean()), 3),
                })

        cb = _PlasticGJCallback()
        sim_runner = SimRunner(p, callbacks=cb)
        orig_init_dyn = Simulator.init_dynamics

        def _wrapped_init_dyn(self_sim, phase):
            Simulator.init_dynamics = orig_init_dyn
            orig_init_dyn(self_sim, phase)
            sim_ref["sim"] = self_sim
            sim_ref["cells"] = phase.cells
            # bio_gated: track the voltage gate so fuel transport and boundary_vgate see it
            _install_clean_gj_gate(self_sim, phase, p, sim_ref)

        Simulator.init_dynamics = _wrapped_init_dyn
        orig_pickle = Simulator._pickle_phase
        Simulator._pickle_phase = lambda self_sim, phase: None
        try:
            sim_phase = sim_runner.sim()
        finally:
            Simulator.init_dynamics = orig_init_dyn
            Simulator._pickle_phase = orig_pickle

        vm_final = sim_phase.sim.vm_ave * 1e3
        last = history[-1] if history else {}
        return {
            "arm": arm,
            "n_cells": n_cells,
            "lesion_cells": int(lesion_mask.sum()),
            "boundary_edges": int(boundary_edges.sum()),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "max_ledger_error": float(max_ledger_err),
            "mean_post_lesion_ess": round(total_ess_lesion / max(post_ticks, 1), 4),
            "final": {
                "lesion_vm_mV": round(float(vm_final[lesion_mask].mean()), 2),
                "neighbor_vm_mV": round(float(vm_final[neighbor_mask].mean()), 2),
                "boundary_w": last.get("boundary_w", 0.0),
                "boundary_eff_w": last.get("boundary_eff_w", 0.0),
                "boundary_vgate": last.get("boundary_vgate", 1.0),
                "lesion_pump": last.get("lesion_pump", 0.0),
            },
            "history": history,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_plastic_gj_betse_study(work_root: Path | None = None) -> dict:
    t0 = time.perf_counter()
    arms = {arm: run_plastic_gj_betse_arm(arm, work_root=work_root) for arm in PLASTIC_GJ_ARMS}
    none_v = arms["none"]["final"]["lesion_vm_mV"]
    unif_v = arms["uniform"]["final"]["lesion_vm_mV"]
    plas_v = arms["plastic"]["final"]["lesion_vm_mV"]
    biog_v = arms["bio_gated"]["final"]["lesion_vm_mV"]
    checks = {
        "plastic_beats_none_ess": bool(arms["plastic"]["mean_post_lesion_ess"] > arms["none"]["mean_post_lesion_ess"] + 0.15),
        "plastic_beats_uniform_ess": bool(arms["plastic"]["mean_post_lesion_ess"] > arms["uniform"]["mean_post_lesion_ess"] + 0.05),
        "plastic_more_polarized_than_none_mV": round(none_v - plas_v, 2),
        "plastic_more_polarized_than_uniform_mV": round(unif_v - plas_v, 2),
        "bio_gated_vs_plastic_mV": round(biog_v - plas_v, 2),
        "max_ledger_error": max(a["max_ledger_error"] for a in arms.values()),
    }
    return {
        "study": "betse_plastic_gj",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "arms": arms,
        "checks": checks,
    }



# ---------------------------------------------------------------------------
# Part 4: Wireless Ion-Channel Paracrine Relay (Surrogate + Live BETSE 1.5)
# ---------------------------------------------------------------------------

PARACRINE_ARMS = ("gj_blocked_only", "paracrine_excitatory", "paracrine_inhibitory")


def run_paracrine_surrogate_study() -> dict:
    """Step 1: Test opt-in ion-channel paracrine relay in bioelectric.py with 100% GJ block.

    All gap junctions are blocked (junction = 0.0). Left 25% of an 8x8 tissue suffers
    a focal ATP knockout (atp = 0.05). Compares:
    - `gj_blocked_only`: g_lig = 0.0 (only passive ephaptic g_ec spread).
    - `paracrine_excitatory`: g_lig = 1.2, e_lig = 0.0 mV (ligand-gated cation channel).
    - `paracrine_inhibitory`: g_lig = 1.2, e_lig = -90.0 mV (ligand-gated K+ channel).
    """
    from dataclasses import replace

    w, h = 8, 8
    edges = grid_edges(w, h)
    xs = np.array([i % w for i in range(w * h)], dtype=float)
    lesion = xs < 2.0
    ring1 = (xs >= 2.0) & (xs < 4.0)
    far = xs >= 6.0
    atp = np.where(lesion, 0.05, 1.0)

    arm_params = {
        "gj_blocked_only": BIO_BETSE,
        "paracrine_excitatory": replace(BIO_BETSE, g_lig=1.2, e_lig=0.0),
        "paracrine_inhibitory": replace(BIO_BETSE, g_lig=1.2, e_lig=-90.0),
    }

    arms = {}
    for name, params in arm_params.items():
        t = BioelectricTissue(w * h, edges, p=params)
        t.junction[:] = 0.0  # 100% gap-junction block
        t.relax(atp=1.0, steps=150)  # settle baseline
        base_nb = float(t.v[ring1].mean())
        t.relax(atp=atp, steps=170)  # ~20 s under focal knockout
        arms[name] = {
            "baseline_neighbor_vm_mV": round(base_nb, 2),
            "lesion_vm_mV": round(float(t.v[lesion].mean()), 2),
            "neighbor_vm_mV": round(float(t.v[ring1].mean()), 2),
            "far_vm_mV": round(float(t.v[far].mean()), 2),
            "neighbor_shift_mV": round(float(t.v[ring1].mean()) - base_nb, 2),
            "neighbor_messenger": round(float(t.m[ring1].mean()), 3),
        }

    base_shift = arms["gj_blocked_only"]["neighbor_shift_mV"]
    exc_shift = arms["paracrine_excitatory"]["neighbor_shift_mV"]
    inh_shift = arms["paracrine_inhibitory"]["neighbor_shift_mV"]
    return {
        "study": "surrogate_paracrine_relay",
        "arms": arms,
        "checks": {
            "excitatory_amplifies_neighbor_depol_mV": round(exc_shift - base_shift, 2),
            "inhibitory_opposes_neighbor_depol_mV": round(inh_shift - base_shift, 2),
            "excitatory_depolarizes_beyond_ephaptic": bool(exc_shift > base_shift + 5.0),
            "inhibitory_hyperpolarizes_relative_to_ephaptic": bool(inh_shift < base_shift - 2.0),
        },
    }


def run_paracrine_betse_arm(
    arm: str,
    cfg: BetseBridgeConfig = BetseBridgeConfig(sim_time_s=20.0),
    work_root: Path | None = None,
) -> dict:
    """Step 2: Live BETSE 1.5 ion-channel paracrine relay under 100% gap-junction block.

    Gap junctions are completely blocked (sim.gj_block = 0.0, v_sensitive_gj = False).
    Depolarized lesion cells release an extracellular messenger m(t) that diffuses
    across the Voronoi interstitial graph and opens live Nernst-Planck ligand-gated
    channels on neighbors:
    - `gj_blocked_only`: no ligand-gated channels (passive extracellular spread only).
    - `paracrine_excitatory`: messenger opens ligand-gated Na+ channels (Dm_cells[iNa]).
    - `paracrine_inhibitory`: messenger opens ligand-gated K+ channels (Dm_cells[iK]).
    """
    assert arm in PARACRINE_ARMS
    from betse.science.parameters import Parameters
    from betse.science.phase.phasecallbacks import SimCallbacksBC
    from betse.science.sim import Simulator
    from betse.science.simrunner import SimRunner

    t0 = time.perf_counter()
    tmp_ctx = tempfile.TemporaryDirectory(prefix="betse_para_") if work_root is None else None
    run_dir = Path(tmp_ctx.name) / arm if tmp_ctx is not None else (work_root / arm)

    try:
        cfg_path = _prepare_betse_run_dir(run_dir, cfg)
        p = Parameters.make(str(cfg_path))
        p.v_sensitive_gj = False

        runner = SimRunner(p)
        runner.seed()
        init_phase = runner.init()

        cells = init_phase.cells
        n_cells = int(len(cells.cell_i))
        n_mems = int(len(cells.mem_i))
        centres_um = cells.cell_centres * 1e6
        xs = centres_um[:, 0]
        x_cut = float(np.quantile(xs, 0.25))
        lesion_mask = xs <= x_cut
        neighbor_mask = (xs > x_cut) & (xs <= float(np.quantile(xs, 0.50)))
        far_mask = xs > float(np.quantile(xs, 0.75))

        # Build Voronoi neighbor edges for extracellular interstitial diffusion
        m_cell_a = cells.mem_to_cells[cells.mem_i]
        m_cell_b = cells.mem_to_cells[cells.nn_i]
        is_pair = m_cell_a != m_cell_b
        edge_set = {(min(int(m_cell_a[mi]), int(m_cell_b[mi])), max(int(m_cell_a[mi]), int(m_cell_b[mi])))
                    for mi in np.nonzero(is_pair)[0]}
        edge_pairs = list(edge_set)
        e_a = np.array([k[0] for k in edge_pairs], dtype=int)
        e_b = np.array([k[1] for k in edge_pairs], dtype=int)

        energy = TissueEnergetics(bs.ESSENTIAL, bs.OPTIONAL)
        mito = np.ones(n_cells, dtype=float)
        m_ext = np.zeros(n_cells, dtype=float)

        history = []
        step_counter = {"k": 0}
        sim_ref = {"sim": None, "cells": None, "dm_na_base": None, "dm_k_base": None}

        class _ParacrineCallback(SimCallbacksBC):
            def progressed_next(self) -> None:
                nonlocal m_ext
                sim = sim_ref["sim"]
                c_live = sim_ref["cells"]
                if sim is None or c_live is None:
                    return
                k = step_counter["k"]
                step_counter["k"] += 1
                t_now = float(k * cfg.sampling_rate_s)

                # 100% gap-junction block everywhere
                sim.gj_block = np.zeros(n_mems, dtype=float)

                # Focal 95% fuel knockout on left 25% of cells for t >= 4 s
                inflow = np.full(n_cells, bs.NORMAL_FUEL, dtype=float)
                if t_now >= 4.0:
                    inflow[lesion_mask] = bs.NORMAL_FUEL * 0.05
                out = energy.serve(mito, inflow, np.zeros(n_cells))
                ess_frac = np.clip(out["essential"] / bs.ESSENTIAL, 0.0, 1.0)
                atp_pump = np.clip(ess_frac / bs.PUMP_SHARE, 0.0, 1.0)
                sim.NaKATP_block = atp_pump[c_live.mem_to_cells].astype(float)

                # Read live Vmem (mV) and advance extracellular paracrine messenger (1 s -> 10 substeps)
                vm_mv = sim.vm_ave * 1e3
                if arm != "gj_blocked_only":
                    dt_sub = cfg.sampling_rate_s / 10.0
                    p_rel = 1.0 / (1.0 + np.exp(-(vm_mv - (-45.0)) / 6.0))
                    for _ in range(10):
                        flux = 1.2 * (m_ext[e_b] - m_ext[e_a])
                        diff = np.bincount(e_a, flux, n_cells) - np.bincount(e_b, flux, n_cells)
                        m_ext = np.maximum(0.0, (m_ext + dt_sub * (0.6 * p_rel + diff)) / (1.0 + dt_sub / 3.0))

                    open_frac = (m_ext * m_ext) / (m_ext * m_ext + 0.25 * 0.25)
                    open_mem = open_frac[c_live.mem_to_cells]
                    if arm == "paracrine_excitatory":
                        sim.Dm_scheduled[sim.iNa] = sim_ref["dm_na_base"] * (12.0 * open_mem)
                    elif arm == "paracrine_inhibitory":
                        sim.Dm_scheduled[sim.iK] = sim_ref["dm_k_base"] * (25.0 * open_mem)

                history.append({
                    "t_s": round(t_now, 2),
                    "lesion_vm_mV": round(float(vm_mv[lesion_mask].mean()), 2),
                    "neighbor_vm_mV": round(float(vm_mv[neighbor_mask].mean()), 2),
                    "far_vm_mV": round(float(vm_mv[far_mask].mean()), 2),
                    "neighbor_messenger": round(float(m_ext[neighbor_mask].mean()), 3),
                })

        cb = _ParacrineCallback()
        sim_runner = SimRunner(p, callbacks=cb)
        orig_init_dyn = Simulator.init_dynamics

        def _wrapped_init_dyn(self_sim, phase):
            Simulator.init_dynamics = orig_init_dyn
            orig_init_dyn(self_sim, phase)
            sim_ref["sim"] = self_sim
            sim_ref["cells"] = phase.cells
            sim_ref["dm_na_base"] = np.copy(self_sim.Dm_cells[self_sim.iNa])
            sim_ref["dm_k_base"] = np.copy(self_sim.Dm_cells[self_sim.iK])

        Simulator.init_dynamics = _wrapped_init_dyn
        orig_pickle = Simulator._pickle_phase
        Simulator._pickle_phase = lambda self_sim, phase: None
        try:
            sim_phase = sim_runner.sim()
        finally:
            Simulator.init_dynamics = orig_init_dyn
            Simulator._pickle_phase = orig_pickle

        vm_final = sim_phase.sim.vm_ave * 1e3
        base_nb = history[0]["neighbor_vm_mV"] if history else -69.5
        final_nb = round(float(vm_final[neighbor_mask].mean()), 2)
        return {
            "arm": arm,
            "n_cells": n_cells,
            "lesion_cells": int(lesion_mask.sum()),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "final": {
                "lesion_vm_mV": round(float(vm_final[lesion_mask].mean()), 2),
                "neighbor_vm_mV": final_nb,
                "far_vm_mV": round(float(vm_final[far_mask].mean()), 2),
                "neighbor_shift_mV": round(final_nb - base_nb, 2),
                "neighbor_messenger": round(float(m_ext[neighbor_mask].mean()), 3),
            },
            "history": history,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_paracrine_betse_study(work_root: Path | None = None) -> dict:
    t0 = time.perf_counter()
    surrogate = run_paracrine_surrogate_study()
    betse_arms = {arm: run_paracrine_betse_arm(arm, work_root=work_root) for arm in PARACRINE_ARMS}
    base_v = betse_arms["gj_blocked_only"]["final"]["neighbor_vm_mV"]
    exc_v = betse_arms["paracrine_excitatory"]["final"]["neighbor_vm_mV"]
    inh_v = betse_arms["paracrine_inhibitory"]["final"]["neighbor_vm_mV"]
    return {
        "study": "paracrine_ion_channel_relay",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "surrogate": surrogate,
        "live_betse": betse_arms,
        "checks": {
            "surrogate_excitatory_works": surrogate["checks"]["excitatory_depolarizes_beyond_ephaptic"],
            "surrogate_inhibitory_works": surrogate["checks"]["inhibitory_hyperpolarizes_relative_to_ephaptic"],
            "betse_excitatory_neighbor_delta_mV": round(exc_v - base_v, 2),
            "betse_inhibitory_neighbor_delta_mV": round(inh_v - base_v, 2),
            "betse_excitatory_depolarizes_neighbors": bool(exc_v - base_v > 5.0),
            "betse_inhibitory_hyperpolarizes_neighbors": bool(inh_v - base_v < -2.0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Option C Hybrid BETSE Bridge Study")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = run_hybrid_study()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.out, "wt", encoding="utf-8") as fh:
            json.dump(res, fh)
    if args.format == "json":
        print(json.dumps(res, indent=2))
    else:
        print(f"BETSE Hybrid Bridge ({res['elapsed_s']}s)")
        print("  Surrogate checks:", res["surrogate_verification"]["checks"])
        print("  Live BETSE checks:", res["live_checks"])


if __name__ == "__main__":
    main()

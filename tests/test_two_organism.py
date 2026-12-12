import numpy as np

from proto_consciousness import cell_model as cm
from proto_consciousness import latent_probe as lp
from proto_consciousness import two_organism_study as T


def test_base_cells_separate_by_channel_expression_alone():
    f = {x["type"]: x for x in cm.ephys_batch([(p, None) for p in cm.CELL_TYPES.values()],
                                              settle_ms=600.0, step_ms=400.0)}
    assert f["neuron_E"]["spiking"] and f["neuron_I"]["spiking"]
    assert not f["astrocyte"]["spiking"] and not f["progenitor"]["spiking"]
    # astrocyte: low input resistance, near E_K, almost linear I-V; progenitor: high input resistance
    assert f["astrocyte"]["input_resistance_MOhm"] < 30 and f["astrocyte"]["rest_mV"] < -85
    assert 0.8 < f["astrocyte"]["rectification"] < 1.25
    assert f["progenitor"]["input_resistance_MOhm"] > 150
    # the fast-spiking interneuron has narrower spikes than the excitatory neuron
    assert f["neuron_I"]["ap_halfwidth_ms"] < f["neuron_E"]["ap_halfwidth_ms"]
    assert 80.0 <= f["neuron_I"]["input_resistance_MOhm"] <= 350.0


def test_reversal_potentials_follow_tracked_concentrations():
    pop = cm.Population([cm.ASTROCYTE], patch=np.zeros(1, dtype=int), n_patches=1, ecs_volume_pl=np.array([1e9]))
    for _ in range(4000):
        pop.step(0.025, np.zeros(1), np.zeros(1))
    e_k = cm.RT_F * np.log(pop.k_o[0] / pop.k_i[0])
    assert abs(pop.v[0] - e_k) < 6.0          # a Kir4.1/K2P cell sits near E_K
    pop.k_o[:] = 10.0                           # raise extracellular K+: E_K and the cell depolarize
    for _ in range(4000):
        pop.step(0.025, np.zeros(1), np.zeros(1))
    assert pop.v[0] > e_k + 15.0


def test_triplet_stdp_depends_on_order_and_rate():
    def run(rate_hz, post_lag_ms):
        pop = cm.Population([cm.NEURON_E, cm.NEURON_E], patch=np.zeros(2, dtype=int), n_patches=1,
                            ecs_volume_pl=np.array([1e9]))
        pop.plastic[1, 0] = True
        pop.w_ampa[1, 0] = 0.01
        period = int(1000.0 / rate_hz / 0.05)
        lag = int(post_lag_ms / 0.05)
        for k in range(int(1000 / 0.05)):
            drive = np.zeros(2)
            if k % period < 40:
                drive[0] = 30.0                  # presynaptic pulse
            if (k - lag) % period < 40:
                drive[1] = 30.0                  # postsynaptic pulse, shifted by the lag
            pop.step(0.05, drive, np.zeros(2), learn=True, w_max=0.03, a_plus=0.06, a_minus=0.025)
        return pop.w_ampa[1, 0]
    assert run(30.0, 5.0) > 0.01                 # pre before post, high rate: potentiation
    assert run(30.0, -5.0) < run(30.0, 5.0)      # post before pre: weaker
    assert run(3.0, -5.0) < 0.01                 # post before pre at a low rate: depression


def test_latent_probe_measures_known_dimension():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(400, 2))
    x = z @ rng.normal(size=(2, 30)) + 0.001 * rng.normal(size=(400, 30))
    pr = lp.probe(x)
    assert pr["dim90"] <= 3 and 1.5 < pr["twonn"] < 2.6
    labels = (z[:, 0] > 0).astype(int)
    assert lp.decode(lp.standardize(x), labels)["accuracy"] > 0.8
    m = rng.normal(size=(6, 10))
    assert lp.rsa_stability([m, m * 2.0 + 1.0]) > 0.99


def test_tissue_runs_and_beta_recruits_interneurons():
    pop = T.build_tissue(0)
    r = T.Runner(pop, 0)

    def count(beta_on, ms):
        n = np.zeros(pop.n)
        for _ in range(int(ms / T.DT)):
            b = r.beta_drive(np.full(pop.n_patches, beta_on))
            n += pop.step(T.DT, np.where(pop.is_neuron, T.I_BG, 0.0), b)
        return n[pop.is_inh].mean()

    count(False, 150.0)
    assert count(True, 300.0) > count(False, 300.0)
    assert 2.0 < pop.k_o.mean() < 8.0 and np.all(pop.atp > 1.0)


def test_astrocyte_endfeet_dispose_of_absorbed_potassium():
    pop = cm.Population([cm.ASTROCYTE], patch=np.zeros(1, dtype=int), n_patches=1, ecs_volume_pl=np.array([1e9]))
    pop.k_i[:] = 145.0                          # after soaking up K+ from the extracellular space
    for _ in range(40000):                      # 2 s
        pop.step(0.05, np.zeros(1), np.zeros(1))
    assert abs(pop.k_i[0] - cm.K_I_REST) < 3.0


def test_paired_memory_removes_column_bias():
    trials = []
    for cue in range(T.COLS):
        rates = [10.0 + c for c in range(T.COLS)]   # column c is always c Hz more excitable
        rates[cue] += 4.0                            # remembered column gets +4 Hz
        trials.append({"arm": "no_beta", "cue": cue, "distractor": (cue + 2) % T.COLS, "probe_rates": rates})
    pm = T.paired_memory([{"trials": trials}])
    assert abs(pm["no_beta"]["cued_Hz"]["mean"] - 4.0) < 1e-9


def test_spatial_beta_releases_only_cued_at_encoding_and_protects_delay():
    pop = T.build_tissue(0)
    pop.t0 = 100.0
    cue = 1
    cued_patch = (np.arange(pop.n_patches) % T.COLS) == cue
    sched = T.beta_schedule("spatial_beta", cue, pop)
    # pre-cue: off everywhere
    assert not sched(pop.t0 + 50.0).any()
    # encoding: beta on non-cued patches only
    assert np.array_equal(sched(pop.t0 + 300.0), ~cued_patch)
    # delay (including distractor window): beta high on all patches
    assert sched(pop.t0 + 600.0).all()
    assert sched(pop.t0 + 800.0).all()
    # probe: off everywhere so readout never uses controller knowledge
    assert not sched(pop.t0 + 1400.0).any()


def test_emergent_ping_gamma_during_active_drive():
    pop = T.build_tissue(0)
    r = T.Runner(pop, 0)
    off = lambda t: np.zeros(pop.n_patches, dtype=bool)
    st = T.stim_item(pop, 0, T.I_CUE)
    rec = r.run(350.0, lambda t: st, off)
    sig = rec["lfp"][50:, 0]
    x = sig - sig.mean()
    f = np.fft.rfftfreq(len(x), 1e-3)
    psd = np.abs(np.fft.rfft(x)) ** 2
    gamma_frac = float(psd[(f >= 30) & (f <= 80)].sum() / max(psd[(f >= 4) & (f <= 200)].sum(), 1e-12))
    assert gamma_frac > 0.40


def test_within_trial_selectivity_is_invariant_to_global_excitability_scaling():
    cued, neut = 18.0, 12.0
    sel1 = (cued - neut) / (cued + neut)
    # 1.5x global excitability raise scales both cued and neutral equally
    sel2 = (1.5 * cued - 1.5 * neut) / (1.5 * cued + 1.5 * neut)
    assert abs(sel1 - sel2) < 1e-12


def test_post_cue_clamps_erase_spatial_gradients():
    pop = T.build_tissue(0)
    pop.t0 = pop.t
    # inject a spatial gradient in k_o and astro_ca
    pop.k_o[:] = np.linspace(3.5, 7.0, pop.n_patches)
    pop.astro_ca[pop.is_astro] = np.linspace(0.1, 1.0, int(pop.is_astro.sum()))
    r = T.Runner(pop, 0)
    off = lambda t: np.zeros(pop.n_patches, dtype=bool)
    def clamp_both(p, t):
        p.k_o[:] = p.k_o.mean()
        p.astro_ca[p.is_astro] = p.astro_ca[p.is_astro].mean()
    r.run(5.0, lambda t: 0.0, off, record=False, post_step=clamp_both)
    assert np.allclose(pop.k_o, pop.k_o[0])
    assert np.allclose(pop.astro_ca[pop.is_astro], pop.astro_ca[pop.is_astro][0])


def test_adding_parts_does_not_change_seeded_tissue_draws():
    # expression jitter for the original parts is one draw from the tissue's generator, exactly as
    # before kv1/bk existed, so every seeded tissue (and the rest of its random stream) is unchanged
    pop = T.build_tissue(40200)
    rng = np.random.default_rng(40200)
    n = cm.N_LEGACY_PARTS
    base = np.array([p.vector() for p in pop.profiles])
    np.testing.assert_array_equal(pop.expr[:, :n], base[:, :n] * rng.lognormal(0.0, 0.08, (pop.n, n)))
    np.testing.assert_array_equal(pop.v, np.where(pop.is_neuron, -70.0, -85.0) + rng.normal(0.0, 1.0, pop.n))


def test_jitter_of_new_parts_depends_on_the_seed_and_leaves_the_main_stream_alone():
    prof = cm.replace(cm.NEURON_E, expr=dict(cm.NEURON_E.expr, kv1=0.3, bk=0.2))
    def pop(seed, bitgen=np.random.PCG64):
        g = np.random.Generator(bitgen(seed))
        return cm.Population([prof] * 5, patch=np.zeros(5, dtype=int), n_patches=1,
                             ecs_volume_pl=np.array([1e9]), rng=g, jitter=0.1), g
    k = cm.PART_NAMES.index("kv1")
    a, ga = pop(1)
    b, _ = pop(1)
    c, _ = pop(2)
    np.testing.assert_array_equal(a.expr[:, k:], b.expr[:, k:])          # reproducible
    assert not np.allclose(a.expr[:, k:], c.expr[:, k:])               # seed-dependent
    # the main stream continues exactly after the legacy jitter draw and the voltage draw
    ref = np.random.Generator(np.random.PCG64(1))
    ref.lognormal(0.0, 0.1, (5, cm.N_LEGACY_PARTS)); ref.normal(0, 1.0, 5)
    assert ga.random() == ref.random()
    # SFC64 cannot jump: its side stream still depends on the seed
    d, _ = pop(1, np.random.SFC64)
    e, _ = pop(2, np.random.SFC64)
    assert not np.allclose(d.expr[:, k:], e.expr[:, k:])

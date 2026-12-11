import numpy as np

from proto_consciousness import drift_geometry_study as dg


def _session(T, rng, noise=0.05):
    labels = np.repeat(np.arange(dg.BINS), dg.TEST_PER_BIN)
    X = T[:, labels].T + rng.normal(0, noise, (len(labels), T.shape[0]))
    return np.maximum(X, 0.0), labels


def _place_map(n=120, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0, dg.BINS - 1, n)
    grid = np.arange(dg.BINS)
    return np.exp(-0.5 * ((grid[None] - centres[:, None]) / 1.0) ** 2) * rng.uniform(0.5, 1.5, (n, 1))


def test_a_rigid_rotation_of_the_map_keeps_its_geometry_and_can_be_undone():
    rng = np.random.default_rng(1)
    T = _place_map()
    Q = np.linalg.qr(rng.normal(size=(T.shape[0], T.shape[0])))[0]
    sessions = [_session(T, rng), _session(Q @ T + 0.3, rng)]  # rotate and translate every unit's tuning
    geo = dg.geometry(sessions, 0, homology=False)
    assert abs(geo["edge"][1]) < 0.2
    nb = dg.GaussianNB().fit(*sessions[0])
    raw = dg.mae(nb.predict(sessions[1][0]), sessions[1][1])
    aligned = dg.align(sessions)
    fixed = dg.mae(nb.predict(aligned[1][0]), aligned[1][1])
    assert raw > 2.0 and fixed < 1.0


def test_independent_drift_of_each_unit_breaks_the_geometry():
    rng = np.random.default_rng(2)
    T = _place_map()
    drifted = T.copy()
    half = rng.random(len(T)) < 0.5
    drifted[half] = np.array([rng.permutation(row) for row in T[half]])  # half the units retune at random
    sessions = [_session(T, rng), _session(drifted, rng)]
    assert dg.geometry(sessions, 0, homology=False)["edge"][1] > 0.5


def test_map_layer_responses_are_non_negative_and_learning_forms_place_like_units():
    rng = np.random.default_rng(3)
    grid = np.arange(dg.BINS * dg.PER_BIN) / dg.PER_BIN
    dims = np.linspace(0, dg.BINS, 64)
    maps = np.exp(-0.5 * ((grid[:, None] - dims[None]) / 1.0) ** 2) * 10
    lib = {"brownout": {"maps": maps, "mu": maps.mean(0), "sd": np.maximum(maps.std(0), 1.0)}}
    layer = dg.MapLayer.new(64, rng)
    for _ in range(15):
        dg._session(layer, lib, "brownout", rng, learn=True, sigma=0.0)
    X, labels = dg._session(layer, lib, "brownout", rng, learn=False, sigma=0.0)
    assert (X >= 0).all()
    T = dg.tuning(X, labels)
    active = T.max(1) > 0
    assert active.sum() > 40  # homeostasis keeps most units in use
    peaks = T[active].argmax(1)
    assert len(np.unique(peaks)) >= dg.BINS - 2  # the units tile the body axis


def test_oracle_rotation_compensation_is_exact_without_noise():
    rng = np.random.default_rng(4)
    sessions = [_session(_place_map(), rng)]
    res = dg.oracle_noise_test(sessions, 0)
    assert res["curves"]["rotation"][0] == res["curves"]["shear_1.0"][0]

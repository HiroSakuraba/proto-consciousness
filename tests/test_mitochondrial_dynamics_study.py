import numpy as np
import pytest

from proto_consciousness.bioenergetic_tissue import TissueEnergetics
from proto_consciousness.cellular_mechanisms_study import simulate_ei_myelin
from proto_consciousness.mitochondrial_dynamics_study import (
    LOCKED_SETTING,
    run_mitochondrial_trial,
)
from proto_consciousness.option5_two_tier_study import make_partitioned_large_environment


@pytest.mark.parametrize("physiology", ["linear", "bioenergetic"])
def test_mitochondrial_dynamics_conserves_both_fuel_and_organelles(physiology):
    world = make_partitioned_large_environment(17, "burst")
    trace = simulate_ei_myelin(world, mode="adaptive_1hop", seed=17)

    def run(**kw):
        return run_mitochondrial_trial(world, LOCKED_SETTING, trace, seed=17, physiology=physiology, **kw)

    static = run(use_miro=False, use_tnt=False)
    miro = run(use_miro=True, use_tnt=False)
    full = run(use_miro=True, use_tnt=True)
    yoked = run(use_miro=True, use_tnt=True, yoked_routing=True)

    for res in (static, miro, full, yoked):
        assert res["fuel_error"] < 1e-9
        assert res["mito_error"] < 1e-9

    assert static["miro_moved"] == 0.0 and static["tnt_moved"] == 0.0
    assert miro["miro_moved"] > 0.0 and miro["tnt_moved"] == 0.0
    assert full["miro_moved"] > 0.0 and full["tnt_moved"] > 0.0
    assert full["score"] > static["score"]


def test_tissue_tables_match_reference_and_penalize_thin_cells():
    tissue = TissueEnergetics(0.22, 0.26)
    out = tissue.serve(np.array([1.0, 0.28, 1.0]), np.array([5.0, 5.0, 0.0]), np.zeros(3))
    # The reference cell serves essential work at exactly the old 1:1 fuel rate.
    assert out["essential"][0] == pytest.approx(0.22)
    assert out["fuel_essential"][0] == pytest.approx(0.22, rel=1e-3)
    # A cell with 28% of its mitochondria leans on glycolysis: the same work costs far more fuel.
    assert out["fuel_essential"][1] > 2.5 * out["fuel_essential"][0]
    # No fuel, no service.
    assert out["essential"][2] == 0.0 and out["fuel_essential"][2] == 0.0

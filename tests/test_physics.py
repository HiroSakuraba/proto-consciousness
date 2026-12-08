"""Energy and heat, checked against the contract rather than against a flag."""

import numpy as np

from proto_consciousness.physics import (
    TransferRequest,
    antisymmetric_residual,
    heat_exchange_flows,
    monitor_urgency,
    resolve_transfers,
    step_heat,
    take_up,
)


def test_two_demands_are_scaled_to_stock_and_antisymmetric():
    energies = np.array([6.0, 0.0, 0.0])
    committed = np.array([0.5, 0.0, 0.0])
    _net, accepted, flow = resolve_transfers(
        energies,
        committed,
        [TransferRequest(0, 1, 5.0, 1), TransferRequest(0, 2, 5.0, 2)],
    )
    assert abs(sum(req.amount for req in accepted) - 5.5) < 1e-12
    assert abs(accepted[0].amount - accepted[1].amount) < 1e-12
    assert antisymmetric_residual(flow) < 1e-12
    assert abs(flow[0, 1] + flow[1, 0]) < 1e-12


def test_honored_transfer_id_is_ignored():
    energies = np.array([10.0, 0.0])
    committed = np.zeros(2)
    _net, accepted, _flow = resolve_transfers(
        energies, committed, [TransferRequest(0, 1, 3.0, tid=7)], honored={7}
    )
    assert accepted == []


def test_heat_exchange_is_antisymmetric_and_dissipation_enters_the_bath():
    temps = np.array([50.0, 10.0])
    flows = heat_exchange_flows(temps, [(0, 1)], conductance=0.2)
    assert abs(float(flows.sum())) < 1e-12
    assert flows[0] < 0.0 and abs(flows[0] + flows[1]) < 1e-12
    hotter, bath = step_heat(40.0, activity=0.0, leak=0.0, exchange_in=0.0, dissipation=0.0)
    assert hotter == 40.0 and bath == 0.0
    cooled, bath = step_heat(40.0, activity=0.0, leak=0.0, exchange_in=0.0, dissipation=0.5, ambient=30.0)
    assert cooled < 40.0
    assert abs((40.0 - cooled) - bath) < 1e-12
    # Activity creates heat on top of the exchange.
    active, _bath = step_heat(30.0, activity=2.0, leak=0.0, exchange_in=0.0, dissipation=0.0, heat_fraction=0.5)
    assert active == 31.0


def test_uptake_cannot_exceed_the_source():
    energy, source, drawn = take_up(10.0, source=3.0, requested=10.0, cap=5.0)
    assert drawn == 3.0
    assert energy == 13.0
    assert source == 0.0


def test_urgency_rises_as_the_margin_shrinks():
    calm = monitor_urgency(40.0, 30.0, heat_leak=0.0)
    hot = monitor_urgency(40.0, 85.0, heat_leak=20.0)
    broke = monitor_urgency(8.0, 30.0, heat_leak=0.0)
    assert calm < 0.05
    assert hot > 0.9
    assert broke > calm

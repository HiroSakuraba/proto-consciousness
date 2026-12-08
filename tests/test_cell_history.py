import pytest

from proto_consciousness.cell_history import (
    HALF_CYCLE, NOTE_CAPACITY, NOTE_LIFETIME, READ_COST, WRITE_COST, CellClock, HistoryOptions,
)
from proto_consciousness.cell_history_study import new_tissue, run_seed, training_schedule


def test_clock_free_runs_and_local_dawn_resets_its_phase():
    clock = CellClock(HALF_CYCLE - 0.5, 1.0)
    previous = clock.advance(False)
    assert clock.crossed(previous, HALF_CYCLE)
    assert clock.context == 1
    clock.advance(False)
    assert clock.phase == HALF_CYCLE + 1.5
    clock.advance(True)
    assert clock.phase == 0
    clock.advance(True)
    assert clock.phase == 1


def test_local_scratchpad_is_bounded_ages_and_charges_the_owner():
    body = new_tissue(512, 1, HistoryOptions(), blocks=1, reversal_blocks=1)
    node, peer = body.site, body.reporter
    phase = body.cells[node].clock.context
    starting_reserve = body.node_reserves[node]
    for index in range(NOTE_CAPACITY + 2):
        body.write_note(node, "cue_outcome", peer, index)
    notes = body.cells[node].notes
    assert len(notes) == NOTE_CAPACITY
    assert notes[0].value == 2
    assert not body.cells[peer].notes
    assert [note.value for note in body.read_notes(node, "cue_outcome", phase, peer)] == [33, 32, 31]
    assert body.node_reserves[node] == pytest.approx(starting_reserve - WRITE_COST * 34 - READ_COST)
    body.tick = NOTE_LIFETIME + 1
    assert body.read_notes(node, "cue_outcome", phase, peer) == ()
    body.replace_nodes((node,))
    assert not body.cells[node].notes
    assert body.energy_error < 1e-7


@pytest.mark.parametrize("shuffled", [True, False])
def test_cue_and_shortage_counts_are_matched_at_each_phase(shuffled):
    for reliable in range(2):
        schedule = training_schedule(seed=1, blocks=1, reliable_phase=reliable, shuffled=shuffled)
        for phase in range(2):
            windows = schedule[phase::2]
            assert sum(cue for cue, _ in windows) == 2
            assert sum(shortage for _, shortage in windows) == 2
            expected_matches = 2 if phase == reliable else int(reliable == 0)
            assert sum(cue and shortage for cue, shortage in windows) == (1 if shuffled else expected_matches)


def test_held_out_preparation_uses_the_learned_phase_and_delivered_stress():
    full = run_seed((512, 1, "full"), blocks=4, reversal_blocks=1)
    early = full["initial_test"]["phases"]["0"]
    assert early["cue_shortage"]["cue_opened"] and early["cue_shortage"]["prepared_early"]
    assert early["cue_shortage"]["reporter_reserve_floor"] > early["silent_shortage"]["reporter_reserve_floor"]
    assert early["shift_phase"]["cue_opened"] and not early["shift_phase"]["prepared_early"]
    assert full["reads"] > 0 and full["writes"] > 0
    blocked = run_seed((512, 1, "no_stress"), blocks=1, reversal_blocks=1)
    assert sum(row["contact_hops"] for row in blocked["initial_training"]) > 0
    assert sum(row["reports_read"] for row in blocked["initial_training"]) == 0
    assert all(p["cue_count"] == 0 for p in blocked["receiver_predictions"])

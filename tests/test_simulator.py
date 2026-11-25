import pytest
from simulator import prepare, simulate
from designs import tubes_for_length, F_A_for_total, design_2
from sweep import evaluate
from studies.common import FINAL_3


def test_tubes_for_length_rounds_up():
    """400 kg in 10" tubes 3 m long needs 5.x tubes, rounded up to 6."""
    assert tubes_for_length(400.0, 10, "b", 3.0) == 6


def test_F_A_for_total_gives_total_feed():
    """The feed built with F_A_for_total has exactly the requested total flow."""
    d = design_2(
        {
            "F_A": F_A_for_total(1.2, 0.12, total=230.0),
            "E_to_A": 1.2,
            "inert_fraction": 0.12,
        }
    )
    assert d.feed.F_T == pytest.approx(230.0)


def test_prepare_sets_F_A_from_feed_total():
    """Without F_A, prepare sets it so the feed totals feed_total."""
    p = prepare("design_2", {"E_to_A": 1.2}, feed_total=240.0)
    assert design_2(p).feed.F_T == pytest.approx(240.0)


def test_prepare_sets_tubes_from_length():
    """Design 1 with 400 kg in 10" tubes gets the tube count of 3 m tubes; design 2 gets both beds sized."""
    p1 = prepare("design_1", {"W": 400.0, "nps": 10})
    assert p1["n_tubes"] == tubes_for_length(400.0, 10, "b", 3.0)
    p2 = prepare("design_2", {"W1": 800.0, "nps1": 12, "W2": 3000.0, "nps2": 12})
    assert p2["n_tubes1"] == tubes_for_length(800.0, 12, "b", 3.0)
    assert p2["n_tubes2"] == tubes_for_length(3000.0, 12, "b", 3.0)


def test_prepare_keeps_explicit_values():
    """F_A and tube counts given explicitly are not replaced."""
    p = prepare("design_2", {"F_A": 20.0, "n_tubes1": 7, "n_tubes2": 9})
    assert (p["F_A"], p["n_tubes1"], p["n_tubes2"]) == (20.0, 7, 9)


def test_prepare_does_not_modify_params():
    """The caller's dict is copied, not modified."""
    params = {"W1": 800.0}
    prepare("design_2", params)
    assert params == {"W1": 800.0}


def test_prepare_rejects_unknown_design():
    """An unknown design name raises ValueError naming it."""
    with pytest.raises(ValueError, match="design_4"):
        prepare("design_4")


def test_simulate_unknown_parameter_raises():
    """A misspelled parameter is still caught (by the design function)."""
    with pytest.raises(ValueError, match="W_2"):
        simulate("design_2", {"W_2": 3000.0})


def test_simulate_final_design():
    """The final design (design 3) runs, every step runs, and its profit matches the final-design study ($1,388.75M/yr)."""
    design, result = simulate("design_3", FINAL_3)
    assert len(result.records) == len(design.steps)
    assert evaluate(design)["profit"] == pytest.approx(1.38875e9, rel=1e-4)


def test_simulate_design_3_runs():
    """Design 3 (no tubes to size) runs with its defaults."""
    design, result = simulate("design_3")
    assert len(result.records) == len(design.steps)

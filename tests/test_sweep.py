import pytest
from sweep import grid, evaluate, sweep
from designs import design_1
from constraints import all_satisfied, check_constraints
from flowsheet import run_flowsheet


def test_grid_single_parameter():
    """grid(nps=[2, 4]) gives [{"nps": 2}, {"nps": 4}]."""
    assert grid(nps=[2, 4]) == [{"nps": 2}, {"nps": 4}]


def test_grid_all_combinations():
    """grid(a=[1, 2], b=[3, 4, 5]) gives 6 dicts, one per combination."""
    assert grid(a=[1, 2], b=[3, 4, 5]) == [
        {"a": 1, "b": 3},
        {"a": 1, "b": 4},
        {"a": 1, "b": 5},
        {"a": 2, "b": 3},
        {"a": 2, "b": 4},
        {"a": 2, "b": 5},
    ]


def test_evaluate_row_contents():
    """A design_1 row contains its parameters, metrics, constraint values, ok_ flags, feasible, profit and capital."""
    row = evaluate(design_1({"nps": 4}))
    for key in [
        "nps",
        "yield_F",
        "max_T",
        "ok_max_T",
        "feasible",
        "profit",
        "capital",
        "error",
    ]:
        assert key in row
    assert row["nps"] == 4
    assert row["error"] is None


def test_evaluate_feasible_matches_all_satisfied():
    """row["feasible"] equals all_satisfied(check_constraints(...)) for the same design."""
    d = design_1({"nps": 4})
    row = evaluate(d)
    run = run_flowsheet(d.feed, d.steps)

    assert row["feasible"] == all_satisfied(check_constraints(run, d.feed))


def test_evaluate_records_infeasible_run():
    """A design whose pressure collapses gives feasible=False and an error mentioning the pressure, without raising."""
    row = evaluate(design_1({"nps": 1, "n_tubes": 1}))
    assert not row["feasible"]
    assert "dropped below" in row["error"]


def test_sweep_one_row_per_param_set():
    """Three parameter sets give a DataFrame with three rows, in the same order."""
    param_sets = [{"nps": 2}, {"nps": 4}, {"nps": 6}]
    df = sweep(design_1, param_sets)
    assert len(df) == 3
    assert list(df["nps"]) == [2, 4, 6]


def test_sweep_raises_on_unknown_parameter():
    """A misspelled parameter stops the sweep with ValueError (it is not recorded as infeasible)."""
    param_set = [{"npss": 2}]
    with pytest.raises(ValueError, match="npss"):
        sweep(design_1, param_set)

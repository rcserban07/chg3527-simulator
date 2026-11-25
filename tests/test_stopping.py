import pandas as pd
import pytest
from stopping import worth_it, stopping_rule, beds_by_rule


def toy_run(p):
    """Fake evaluate(): profit 1000 + 40x - 5x², always feasible.
    Gains from x = 0: +3.5 %, +2.4 %, +1.4 %, then +0.47 % (x = 3 -> 4, rejected)."""
    x = p["x"]
    return {"feasible": True, "profit": 1000 + 40 * x - 5 * x**2}


def toy_candidates(p):
    """One step: x + 1."""
    return [(f"x -> {p['x'] + 1}", {**p, "x": p["x"] + 1})]


def test_worth_it_rejects_exactly_threshold():
    """1005 vs 1000 is exactly 0.5 %: not worth it. 1006 vs 1000 is."""
    assert not worth_it(1005, 1000)
    assert worth_it(1006, 1000)


def test_stopping_rule_stops_at_toy_optimum():
    """Starting from x = 0, the rule climbs one step at a time and stops at x = 3."""
    p, profit, _ = stopping_rule(toy_run, {"x": 0}, toy_candidates)
    assert p["x"] == 3
    assert profit == pytest.approx(1075)


def test_stopping_rule_does_not_modify_start():
    """The starting dict is unchanged after the call."""
    start = {"x": 0}
    stopping_rule(toy_run, start, toy_candidates)
    assert start == {"x": 0}


def test_stopping_rule_takes_best_step_each_round():
    """With two steps offered (x + 1 and x + 2), the larger gain is accepted."""

    def two_steps(p):
        return [("+1", {**p, "x": p["x"] + 1}), ("+2", {**p, "x": p["x"] + 2})]

    _, _, log = stopping_rule(toy_run, {"x": 0}, two_steps)
    first_round = [e for e in log if e["round"] == 1]
    assert [e["step"] for e in first_round if e["accepted"]] == ["+2"]


def test_stopping_rule_skips_infeasible_candidates():
    """A candidate whose run() says feasible=False is never accepted: here x = 1 is infeasible,
    so the only step from x = 0 is skipped and the rule stops at once."""

    def run_x1_infeasible(p):
        return {**toy_run(p), "feasible": p["x"] != 1}

    p, profit, log = stopping_rule(run_x1_infeasible, {"x": 0}, toy_candidates)
    assert p["x"] == 0
    assert profit == pytest.approx(1000)
    assert log == []


def test_stopping_rule_logs_every_attempt():
    """The log has one entry per feasible attempt, and exactly one accepted entry per accepted round."""
    _, _, log = stopping_rule(toy_run, {"x": 0}, toy_candidates)
    assert len(log) == 4  # x -> 1, 2, 3 accepted; x -> 4 rejected
    assert [e["accepted"] for e in log] == [True, True, True, False]
    assert log[-1]["gain (%)"] == pytest.approx(100 * 5 / 1075)


def test_beds_by_rule_picks_fewest_worth_it():
    """
    With profits 100.0 / 101.0 / 101.2 for 2 / 3 / 4 beds (all feasible),
    only the 3-bed rows are returned (+1 % accepted, +0.2 % rejected).
    """
    df = pd.DataFrame(
        {
            "n_beds": [2, 2, 3, 3, 4],
            "feasible": [True] * 5,
            "profit": [99.0, 100.0, 100.5, 101.0, 101.2],
        }
    )
    chosen = beds_by_rule(df)
    assert set(chosen["n_beds"]) == {3}
    assert len(chosen) == 2


def test_beds_by_rule_ignores_infeasible_rows():
    """An infeasible 4-bed row with a high profit does not count."""
    df = pd.DataFrame(
        {
            "n_beds": [2, 3, 4],
            "feasible": [True, True, False],
            "profit": [100.0, 101.0, 200.0],
        }
    )
    assert set(beds_by_rule(df)["n_beds"]) == {3}


def test_beds_by_rule_raises_without_feasible_rows():
    """No feasible row at all: ValueError."""
    df = pd.DataFrame({"n_beds": [2], "feasible": [False], "profit": [100.0]})
    with pytest.raises(ValueError, match="No feasible run"):
        beds_by_rule(df)

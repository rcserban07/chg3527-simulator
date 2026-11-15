import pytest
from economics import capital_cost
from flowsheet import run_flowsheet


def test_capital_catalyst_uses_W_used(flowsheet_test_run):
    costs = capital_cost(flowsheet_test_run)
    assert costs["catalyst"] == pytest.approx(1_735.7, rel=1e-4)


def test_capital_reactor_volume_from_bulk_density(flowsheet_test_run):
    costs = capital_cost(flowsheet_test_run)
    assert costs["reactors"] == pytest.approx(308.71, rel=1e-4)


def test_capital_no_jacket_when_adiabatic(flowsheet_test_run):
    costs = capital_cost(flowsheet_test_run)
    assert costs["jackets"] == pytest.approx(0.0)


def test_capital_counts_fixed_cost_units(
    feed, pbr_settings, hx_settings, separator_settings
):
    steps = [
        ("pbr", pbr_settings),
        ("hx", hx_settings),
        ("separator", separator_settings),
    ]
    run = run_flowsheet(feed, steps)
    costs = capital_cost(run)
    assert costs["heat_exchangers"] == pytest.approx(4_000.0)
    assert costs["separators"] == pytest.approx(50_000.0)


def test_capital_scales_with_trains(flowsheet_test_run):
    cost_single_train = capital_cost(flowsheet_test_run)
    cost_three_trains = capital_cost(flowsheet_test_run, 3)
    assert cost_single_train["total"] * 3 == pytest.approx(cost_three_trains["total"])


def test_capital_total_is_sum_of_parts(flowsheet_test_run):
    costs = capital_cost(flowsheet_test_run)
    assert sum(
        value for key, value in costs.items() if key != "total"
    ) == pytest.approx(costs["total"])


def test_capital_membrane_area_from_bed_volume(feed, pbr_settings):
    run = run_flowsheet(feed, [("pbr", {**pbr_settings, "membrane": True, "W": 5})])
    costs = capital_cost(run)
    assert costs["membranes"] == pytest.approx(49.405, rel=1e-3)

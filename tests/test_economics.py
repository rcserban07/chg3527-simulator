import pytest
from economics import SECONDS_PER_YEAR, capital_cost, annual_economics
from flowsheet import run_flowsheet
from stream import Stream
from constants import JACKET_COST, M, PRICE
from units import iE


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


def test_annual_no_separator_no_revenue(flowsheet_test_run, feed):
    annual_data = annual_economics(flowsheet_test_run, feed)
    assert annual_data["revenue"] == pytest.approx(0.0)


def test_annual_raw_materials_from_feed(flowsheet_test_run, feed):
    annual_data = annual_economics(flowsheet_test_run, feed)
    assert annual_data["raw_materials"] == pytest.approx(138_094_378, rel=1e-6)


def test_annual_raw_materials_include_mixer_added(feed, pbr_settings):
    added_stream = Stream([0, 0, 0, 0, 10, 0, 0, 0], 600.0, 50e5)
    mixer_settings = {"added": added_stream}
    steps = [("pbr", pbr_settings), ("mixer", mixer_settings)]
    run = run_flowsheet(feed, steps)
    annual_data = annual_economics(run, feed)
    assert annual_data["raw_materials"] == pytest.approx(
        138_094_378 + 5_086_126, rel=1e-6
    )


def test_annual_revenue_from_separated_F(
    feed, pbr_settings, economic_separator_settings
):
    steps = [("pbr", pbr_settings), ("separator", economic_separator_settings)]
    run = run_flowsheet(feed, steps)
    annual_data = annual_economics(run, feed)
    assert annual_data["revenue"] == pytest.approx(215_387_301, rel=1e-6)


def test_annual_C_disposal_counts_all_streams(
    feed, pbr_settings, economic_separator_settings
):
    steps = [("pbr", pbr_settings), ("separator", economic_separator_settings)]
    run = run_flowsheet(feed, steps)
    annual_data = annual_economics(run, feed)
    assert annual_data["C_disposal"] == pytest.approx(22_113_781, rel=1e-6)
    assert annual_data["C_kg_per_yr"] == pytest.approx(8_845_512, rel=1e-6)


def test_annual_profit_is_revenue_minus_costs(
    feed, pbr_settings, economic_separator_settings
):
    steps = [("pbr", pbr_settings), ("separator", economic_separator_settings)]
    run = run_flowsheet(feed, steps)
    annual_data = annual_economics(run, feed)
    assert annual_data["profit"] == pytest.approx(55_179_142, rel=1e-6)


def test_annual_scales_with_trains(feed, pbr_settings, economic_separator_settings):
    steps = [("pbr", pbr_settings), ("separator", economic_separator_settings)]
    run = run_flowsheet(feed, steps)
    annual_data_single_train = annual_economics(run, feed)
    annual_data_three_trains = annual_economics(run, feed, 3)
    assert annual_data_single_train["profit"] * 3 == pytest.approx(
        annual_data_three_trains["profit"], rel=1e-6
    )


def test_annual_E_lost_counts_unreacted_E(flowsheet_test_run, feed):
    annual_data = annual_economics(flowsheet_test_run, feed)
    assert annual_data["E_lost_kg_per_yr"] == pytest.approx(2_416_979, rel=1e-6)


def test_capital_catalyst_scales_with_n_tubes(feed, pbr_settings):
    """Catalyst cost with 4 tubes (4× feed) is 4× the cost of 1 tube."""
    steps_one_tube = [("pbr", {**pbr_settings, "n_tubes": 1})]
    run_one_tube = run_flowsheet(feed, steps_one_tube)
    costs_one_tube = capital_cost(run_one_tube)

    big_feed = Stream(feed.F * 4, feed.T, feed.P)
    steps_four_tubes = [("pbr", {**pbr_settings, "n_tubes": 4})]
    run_four_tubes = run_flowsheet(big_feed, steps_four_tubes)
    costs_four_tubes = capital_cost(run_four_tubes)

    assert costs_four_tubes["catalyst"] == pytest.approx(costs_one_tube["catalyst"] * 4)


def test_capital_one_jacket_per_reactor(feed, pbr_settings):
    """A cooled reactor with 10 tubes is charged exactly one JACKET_COST."""
    steps = [("pbr", {**pbr_settings, "U": 750, "Ta": 300.0, "n_tubes": 10})]
    run = run_flowsheet(feed, steps)
    costs = capital_cost(run)
    assert costs["jackets"] == JACKET_COST


def test_annual_recycled_E_reduces_raw_materials(
    feed, pbr_settings, separator_settings
):
    """Recycling E lowers raw materials by exactly the value of the recycled E (per year)."""
    steps_recycle = [
        ("pbr", pbr_settings),
        ("separator", {**separator_settings, "recycle": True}),
    ]
    run_recycle = run_flowsheet(feed, steps_recycle)
    data_recycle = annual_economics(run_recycle, feed)

    steps_no_recycle = [
        ("pbr", pbr_settings),
        ("separator", separator_settings),
    ]
    run_no_recycle = run_flowsheet(feed, steps_no_recycle)
    data_no_recycle = annual_economics(run_no_recycle, feed)

    recycled_E = run_recycle.recycled[0].F[iE]  # mol/s
    expected_saving = recycled_E * M[iE] * PRICE[iE] * SECONDS_PER_YEAR

    saving = data_no_recycle["raw_materials"] - data_recycle["raw_materials"]
    assert saving == pytest.approx(expected_saving)


def test_annual_recycled_E_not_counted_as_lost(feed, pbr_settings, separator_settings):
    """With E recycled, E_lost only counts the E left in the product (the 1% not recovered)."""
    steps = [
        ("pbr", pbr_settings),
        ("separator", {**separator_settings, "recycle": True}),
    ]
    run = run_flowsheet(feed, steps)
    data = annual_economics(run, feed)
    assert data["E_lost_kg_per_yr"] == pytest.approx(
        run.product.F[iE] * M[iE] * SECONDS_PER_YEAR
    )

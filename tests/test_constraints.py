import pytest
from constraints import check_constraints, all_satisfied
from flowsheet import run_flowsheet
from stream import Stream, make_feed


def test_constraints_production_fails_single_train(flowsheet_test_run, feed):
    checks = check_constraints(flowsheet_test_run, feed)
    assert checks["production"]["value"] == pytest.approx(8.6768, rel=1e-3)
    assert not checks["production"]["ok"]


def test_constraints_production_scales_with_trains(flowsheet_test_run, feed):
    checks = check_constraints(flowsheet_test_run, feed, 4)
    assert checks["production"]["value"] == pytest.approx(34.71, rel=1e-2)
    assert checks["production"]["ok"]


def test_constraints_C_fraction_at_last_bed(flowsheet_test_run, feed):
    checks = check_constraints(flowsheet_test_run, feed)
    assert checks["C_fraction"]["value"] == pytest.approx(0.033803, rel=1e-4)
    assert not checks["C_fraction"]["ok"]


def test_constraints_inert_fraction_at_feed(flowsheet_test_run, feed):
    checks = check_constraints(flowsheet_test_run, feed)
    assert checks["inert_fraction"]["value"] == pytest.approx(0.254, rel=1e-3)
    assert checks["inert_fraction"]["ok"]


def test_constraints_max_T_at_limit_fails(flowsheet_test_run, feed):
    """The adiabatic test bed reaches 650 K and stops there: the catalyst deactivates, so max_T fails."""
    checks = check_constraints(flowsheet_test_run, feed)
    assert checks["max_T"]["value"] == pytest.approx(650)
    assert not checks["max_T"]["ok"]


def test_constraints_max_T_below_limit_passes(feed, pbr_settings):
    """A 10 kg bed ends before reaching 650 K (see test_pbr_before_reaching_catalyst_limit): max_T passes."""
    run = run_flowsheet(feed, [("pbr", {**pbr_settings, "W": 10})])
    checks = check_constraints(run, feed)
    assert checks["max_T"]["value"] < 650
    assert checks["max_T"]["ok"]


def test_constraints_membrane_bed_above_573K_fails(feed, pbr_settings):
    run = run_flowsheet(feed, [("pbr", {**pbr_settings, "membrane": True})])
    checks = check_constraints(run, feed)
    assert not checks["membrane_T"]["ok"]


def test_constraints_pbr_feed_flow_above_limit_fails(pbr_settings):
    large_feed = Stream([100, 100, 0, 0, 60, 0, 0, 50], 600.0, 50e5)
    run = run_flowsheet(large_feed, [("pbr", {**pbr_settings, "W": 1})])
    checks = check_constraints(run, large_feed)
    assert not checks["pbr_feed_flow"]["ok"]


def test_all_satisfied_false_if_any_check_fails(flowsheet_test_run, feed):
    checks = check_constraints(flowsheet_test_run, feed)
    assert not all_satisfied(checks)


def test_constraints_rejects_design_without_bed(feed, hx_settings):
    result = run_flowsheet(feed, [("hx", hx_settings)])
    with pytest.raises(ValueError, match="no packed bed"):
        check_constraints(result, feed)


def test_constraints_membrane_check_skipped_without_membrane(flowsheet_test_run, feed):
    checks = check_constraints(flowsheet_test_run, feed)
    assert not checks["membrane_T"]["value"]
    assert checks["membrane_T"]["ok"]


def test_constraints_feed_flow_uses_total_reactor_inlet(feed, pbr_settings):
    """A reactor fed > 250 mol/s fails the feed-flow limit even if each tube gets < 250 mol/s."""
    big_feed = Stream(feed.F * 4, feed.T, feed.P)  # 472 mol/s total, 118 mol/s per tube
    steps = [("pbr", {**pbr_settings, "n_tubes": 4})]
    run = run_flowsheet(big_feed, steps)
    checks = check_constraints(run, big_feed)
    assert checks["pbr_feed_flow"]["value"] == pytest.approx(big_feed.F_T)
    assert not checks["pbr_feed_flow"]["ok"]


def test_constraints_inert_exactly_at_minimum_passes(pbr_settings):
    """A feed built with exactly 12 % inert (make_feed, E/A = 2.4) passes the inert check despite rounding."""
    steps = [("pbr", pbr_settings)]
    feed = make_feed(250 * 0.88 / 4.4, 2.4, 0.12, 582.0, 50e5)
    run = run_flowsheet(feed, steps)
    checks = check_constraints(run, feed)
    assert checks["inert_fraction"]["ok"]

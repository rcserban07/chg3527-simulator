import pytest
from constraints import check_constraints, all_satisfied
from flowsheet import run_flowsheet
from stream import Stream


def test_constraints_production_fails_single_train(constraints_test_run, feed):
    checks = check_constraints(constraints_test_run, feed)
    assert checks["production"]["value"] == pytest.approx(9.983, rel=1e-3)
    assert checks["production"]["ok"] is False


def test_constraints_production_scales_with_trains(constraints_test_run, feed):
    checks = check_constraints(constraints_test_run, feed, 4)
    assert checks["production"]["value"] == pytest.approx(39.93, rel=1e-2)
    assert checks["production"]["ok"] is True


def test_constraints_C_fraction_at_last_bed(constraints_test_run, feed):
    checks = check_constraints(constraints_test_run, feed)
    assert checks["C_fraction"]["value"] == pytest.approx(0.050735, rel=1e-4)
    assert checks["C_fraction"]["ok"] is False


def test_constraints_inert_fraction_at_feed(constraints_test_run, feed):
    checks = check_constraints(constraints_test_run, feed)
    assert checks["inert_fraction"]["value"] == pytest.approx(0.254, rel=1e-3)
    assert checks["inert_fraction"]["ok"] is True


def test_constraints_max_T_at_limit_passes(constraints_test_run, feed):
    checks = check_constraints(constraints_test_run, feed)
    assert checks["max_T"]["value"] == pytest.approx(650)
    assert checks["max_T"]["ok"] is True


def test_constraints_membrane_bed_above_573K_fails(feed, pbr_settings):
    run = run_flowsheet(feed, [("pbr", {**pbr_settings, "membrane": True})])
    checks = check_constraints(run, feed)
    assert checks["membrane_T"]["ok"] is False


def test_constraints_pbr_feed_flow_above_limit_fails(feed, pbr_settings):
    large_feed = Stream([100, 100, 0, 0, 60, 0, 0, 50], 600.0, 50e5)
    run = run_flowsheet(large_feed, [("pbr", {**pbr_settings, "W": 1})])
    checks = check_constraints(run, large_feed)
    assert checks["pbr_feed_flow"]["ok"] is False


def test_all_satisfied_false_if_any_check_fails(constraints_test_run, feed):
    checks = check_constraints(constraints_test_run, feed)
    assert all_satisfied(checks) is False


def test_constraints_rejects_design_without_bed(feed, hx_settings):
    result = run_flowsheet(feed, [("hx", hx_settings)])
    with pytest.raises(ValueError, match="no packed bed"):
        check_constraints(result, feed)


def test_constraints_membrane_check_skipped_without_membrane(
    constraints_test_run, feed
):
    checks = check_constraints(constraints_test_run, feed)
    assert checks["membrane_T"]["value"] is None
    assert checks["membrane_T"]["ok"] is True

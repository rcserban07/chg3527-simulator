import pytest
import math
from metrics import performance
from flowsheet import last_bed
from units import iA, iF
from constraints import check_constraints
from flowsheet import run_flowsheet
from stream import Stream


def test_performance_conversion_of_A(flowsheet_test_run, feed):
    """conversion_A = (A fed - A at last bed outlet) / A fed."""
    metrics = performance(flowsheet_test_run, feed)
    last = last_bed(flowsheet_test_run)
    A_out = last["outlet"].F[iA]
    A_fed = feed.F[iA]
    assert metrics["conversion_A"] == pytest.approx((A_fed - A_out) / A_fed)


def test_performance_yield_of_F(flowsheet_test_run, feed):
    """yield_F = F at last bed outlet / A fed."""
    metrics = performance(flowsheet_test_run, feed)
    last = last_bed(flowsheet_test_run)
    F_out = last["outlet"].F[iF]
    A_fed = feed.F[iA]
    assert metrics["yield_F"] == pytest.approx(F_out / A_fed)


def test_performance_y_C_matches_constraints(flowsheet_test_run, feed):
    """y_C equals the C_fraction value reported by check_constraints."""
    checks = check_constraints(flowsheet_test_run, feed)
    metrics = performance(flowsheet_test_run, feed)
    assert metrics["y_C"] == pytest.approx(checks["C_fraction"]["value"])


def test_performance_selectivity_nan_without_G(a_inert_feed, pbr_settings):
    """With no B in the feed, nothing reacts: no G, so selectivity is nan."""
    steps = [("pbr", pbr_settings)]
    run = run_flowsheet(a_inert_feed, steps)
    metrics = performance(run, a_inert_feed)
    assert math.isnan(metrics["selectivity_FG"])


def test_performance_catalyst_sums_beds_and_tubes(feed, pbr_settings):
    """Two beds with n_tubes=3 and n_tubes=5: catalyst_kg = sum of both W_total."""
    steps = [
        ("pbr", {**pbr_settings, "n_tubes": 3}),
        ("hx", {"T_out": 600.0, "utility": "cooling_water"}),
        ("pbr", {**pbr_settings, "n_tubes": 5}),
    ]
    run = run_flowsheet(feed, steps)
    expected = run.records[0]["info"]["W_total"] + run.records[-1]["info"]["W_total"]
    metrics = performance(run, feed)
    assert metrics["catalyst_kg"] == pytest.approx(expected)


def test_performance_scales_with_trains(flowsheet_test_run, feed):
    """With 2 trains, F_production and catalyst_kg double; conversion, yield, selectivity, y_C don't change."""
    metrics_single_train = performance(flowsheet_test_run, feed)
    metrics_two_trains = performance(flowsheet_test_run, feed, 2)
    assert metrics_two_trains["F_production"] == pytest.approx(
        metrics_single_train["F_production"] * 2
    )
    assert metrics_two_trains["catalyst_kg"] == pytest.approx(
        metrics_single_train["catalyst_kg"] * 2
    )
    assert metrics_single_train["conversion_A"] == metrics_two_trains["conversion_A"]
    assert metrics_single_train["yield_F"] == metrics_two_trains["yield_F"]
    assert (
        metrics_single_train["selectivity_FG"] == metrics_two_trains["selectivity_FG"]
    )
    assert metrics_single_train["y_C"] == metrics_two_trains["y_C"]


def test_performance_rejects_no_A_fed(inert, pbr_settings):
    """A feed with no A raises ValueError."""
    steps = [("pbr", pbr_settings)]
    run = run_flowsheet(inert, steps)
    with pytest.raises(ValueError, match="No A was fed into the reactor"):
        performance(run, inert)


def test_performance_A_fed_includes_mixer_added(feed, pbr_settings):
    """A added by a mixer counts as A fed: conversion uses feed A + added A."""
    mixer_settings = {"added": Stream([10, 0, 0, 0, 0, 0, 0, 0], 600.0, 50e5)}
    steps = [("pbr", pbr_settings), ("mixer", mixer_settings), ("pbr", pbr_settings)]
    run = run_flowsheet(feed, steps)
    metrics = performance(run, feed)
    out = run.records[-1]["outlet"]
    expected = (feed.F[iA] + 10 - out.F[iA]) / (feed.F[iA] + 10)
    assert metrics["conversion_A"] == pytest.approx(expected)

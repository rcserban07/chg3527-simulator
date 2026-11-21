import pytest
import numpy as np
from units import (
    iA,
    iI,
    iD,
    rhs,
    pbr,
    heat_exchanger,
    compressor,
    separator,
    mixer,
    choose_utility,
    pressure_too_low,
)
from stream import Stream
from constants import P_MIN, SCHEDULE_40_ID

LABELS = ["dFA", "dFB", "dFC", "dFD", "dFE", "dFF", "dFG", "dFI", "dTdW", "dPdW"]


def check(name, got, expected, rtol=1e-4):
    """
    Compares each obtained result with an independently-calculated set of values.

    Raises:
        AssertionError if two values don't match. It also mentions where the mismatch is.
    """
    ok = np.isclose(got, expected, rtol=rtol)  # one True/False per term
    if not ok.all():
        bad = [
            f"{LABELS[i]}: got {got[i]:.6g}, expected {expected[i]:.6g}"
            for i in np.where(~ok)[0]
        ]
        raise AssertionError(f"{name} failed → " + "; ".join(bad))


def test_rhs_no_membrane(rhs_state, rhs_expected):
    check(
        "base",
        rhs(0, rhs_state, "b", 0.9, 2000, 393.15, False),
        rhs_expected,
    )


def test_rhs_with_membrane(rhs_state, rhs_expected):
    mem = rhs_expected.copy()
    mem[iD] = 11.3755
    check("membrane", rhs(0, rhs_state, "b", 0.9, 2000, 393.15, True), mem)


def test_rhs_adiabatic(rhs_state, rhs_expected):
    adiab = rhs_expected.copy()
    adiab[8] = -18.6642
    check("U=0", rhs(0, rhs_state, "b", 0.9, 0, 393.15, False), adiab)


def test_pbr_conserves_mass(feed, adiabatic_run):
    out, _, _ = adiabatic_run
    assert out.mass_flow == pytest.approx(feed.mass_flow, rel=1e-4)


def test_inert_unreacted(feed, adiabatic_run):
    out, _, _ = adiabatic_run
    assert out.F[iI] == pytest.approx(feed.F[iI])


def test_pbr_stops_at_catalyst_limit(adiabatic_run):
    out, _, W_limit = adiabatic_run
    assert W_limit == pytest.approx(17.357, rel=1e-3)
    assert out.T == pytest.approx(650.0)


def test_pbr_before_reaching_catalyst_limit(feed):
    _, sol10, W_lim10 = pbr(feed, 10, "b", 0.9)
    assert W_lim10 is None
    assert sol10.y.shape == (10, 200)


def test_pbr_rejects_too_hot_inlet(feed):
    with pytest.raises(ValueError):
        pbr(Stream(feed.F, 660.0, feed.P), 10, "b", 0.9)


def test_pbr_isothermal(feed):
    _, sol_isothermal, _ = pbr(feed, 10, "b", 0.9, isothermal=True)
    assert sol_isothermal.y[8] == pytest.approx(feed.T)


def test_pbr_isothermal_at_limit_runs_full_bed(feed):
    feed.T = 650.0
    _, sol, W_limit = pbr(feed, 10, "b", 0.9, isothermal=True)
    assert sol.t[-1] == 10
    assert W_limit is None


def test_hx_cooling_limitation(feed):
    with pytest.raises(ValueError):
        heat_exchanger(Stream(feed.F, 650.0, feed.P), 300.0, "cooling_water")


def test_hx_heating_limitation(feed):
    with pytest.raises(ValueError):
        heat_exchanger(Stream(feed.F, 300.0, feed.P), 600.0, "steam")


def test_hx_Q(inert):
    _, Q = heat_exchanger(Stream(inert.F, inert.T, inert.P), 600.0)
    assert Q == pytest.approx(-144540, rel=1e-3)


def test_hx_T_out_cooling(inert):
    stream_out, _ = heat_exchanger(Stream(inert.F, inert.T, inert.P), 600.0)
    assert stream_out.T == pytest.approx(600.0)


def test_hx_T_out_heating(inert):
    stream_out, _ = heat_exchanger(
        Stream(inert.F, 500.0, inert.P), 600.0, "molten_salts"
    )
    assert stream_out.T == pytest.approx(600.0)


def test_hx_leaves_inlet_unchanged(inert):
    stream_out, _ = heat_exchanger(inert, 600.0)
    assert inert.T == 650.0
    stream_out.F[iI] = 0
    assert inert.F[iI] == 100


def test_compressor_normal_operation(feed):
    stream_out = compressor(Stream(feed.F, feed.T, 45e5), 50e5)
    assert stream_out.F == pytest.approx(feed.F)
    assert stream_out.T == feed.T
    assert stream_out.P == 50e5


def test_compressor_rejects_beyond_max_dP(feed):
    with pytest.raises(ValueError, match="Compressors"):
        compressor(Stream(feed.F, feed.T, 40e5), 50e5)


def test_compressor_rejects_negative_dP(feed):
    with pytest.raises(ValueError, match="negative"):
        compressor(Stream(feed.F, feed.T, 50e5), 45e5)


def test_compressor_rejects_reactor_overpressure(feed):
    with pytest.raises(ValueError, match="Reactor"):
        compressor(Stream(feed.F, feed.T, 48e5), 52e5)


def test_separator_split(separation_of_A):
    inlet, _, stream_out, stream_separated = separation_of_A
    expected = np.zeros(8)
    expected[iA] = 0.99 * inlet.F[iA]
    assert stream_separated.F == pytest.approx(expected)
    assert stream_out.F[iA] == pytest.approx(0.01 * inlet.F[iA])


def test_separator_conserves_flows(separation_of_A):
    inlet, _, stream_out, stream_separated = separation_of_A
    assert stream_out.F + stream_separated.F == pytest.approx(inlet.F)


def test_separator_keeps_T_and_P(separation_of_A):
    inlet, _, stream_out, stream_separated = separation_of_A
    assert stream_separated.T == stream_out.T == inlet.T
    assert stream_separated.P == stream_out.P == inlet.P


def test_separator_leaves_inlet_unchanged(separation_of_A):
    inlet, inlet_copy, _, _ = separation_of_A
    assert inlet.F == pytest.approx(inlet_copy.F)
    assert inlet.T == inlet_copy.T and inlet.P == inlet_copy.P


def test_separator_raises_error_unknown_species(adiabatic_run):
    inlet = adiabatic_run[0]
    with pytest.raises(ValueError, match="Unknown species"):
        separator(inlet, "Z")


def test_separator_raises_error_wrong_recovery(adiabatic_run):
    inlet = adiabatic_run[0]
    with pytest.raises(ValueError, match="Recovery"):
        separator(inlet, "A", 5)
    with pytest.raises(ValueError, match="Recovery"):
        separator(inlet, "A", -0.1)


def test_mixer_gives_correct_T_out(inert, flow_E_at_300K):
    stream_out = mixer(inert, flow_E_at_300K)
    assert stream_out.T == pytest.approx(533.108, rel=1e-5)
    assert mixer(flow_E_at_300K, inert).T == pytest.approx(533.108, rel=1e-5)


def test_mixer_flows_add(inert, flow_E_at_300K):
    stream_out = mixer(inert, flow_E_at_300K)
    assert stream_out.F == pytest.approx(inert.F + flow_E_at_300K.F)


def test_mixer_equal_stream_temperatures(inert, flow_E_at_300K):
    inert.T = 300
    stream_out = mixer(inert, flow_E_at_300K)
    assert stream_out.T == 300


def test_mixer_pressure_unchanged(inert, flow_E_at_300K):
    inert.P = 40e5
    stream_out = mixer(inert, flow_E_at_300K)
    assert stream_out.P == 40e5


def test_mixer_rejects_low_pressure_added(inert, flow_E_at_300K):
    flow_E_at_300K.P = 40e5
    with pytest.raises(ValueError, match="below"):
        mixer(inert, flow_E_at_300K)


def test_mixer_inlets_unchanged(inert, flow_E_at_300K):
    inert_copy = inert.copy()
    flow_E_at_300K_copy = flow_E_at_300K.copy()
    mixer(inert, flow_E_at_300K)
    assert inert.F == pytest.approx(inert_copy.F) and flow_E_at_300K.F == pytest.approx(
        flow_E_at_300K_copy.F
    )
    assert inert.T == inert_copy.T and flow_E_at_300K.T == flow_E_at_300K_copy.T
    assert inert.P == inert_copy.P and flow_E_at_300K.P == flow_E_at_300K_copy.P


def test_choose_utility_cooling_water():
    """650 → 600 K picks cooling_water."""
    assert choose_utility(650, 600) == "cooling_water"


def test_choose_utility_refrigerant():
    """320 → 290 K picks refrigerant (290 K is too cold for cooling water's 5 K approach)."""
    assert choose_utility(320, 290) == "refrigerant"


def test_choose_utility_steam():
    """320 → 360 K picks steam."""
    assert choose_utility(320, 360) == "steam"


def test_choose_utility_molten_salts():
    """450 → 600 K picks molten_salts (600 K is too hot for steam)."""
    assert choose_utility(450, 600) == "molten_salts"


def test_choose_utility_rejects_impossible_target():
    """320 → 250 K raises ValueError: even refrigerant can only cool to 278.15 K."""
    with pytest.raises(ValueError, match="No utility"):
        choose_utility(320, 250)


def test_pressure_too_low_is_zero_at_P_MIN():
    """pressure_too_low returns 0 when y[9] = P_MIN, and is negative below it."""
    y = np.zeros(10)
    y[9] = P_MIN
    assert pressure_too_low(0, y) == pytest.approx(0)
    y[9] = P_MIN - 1
    assert pressure_too_low(0, y) < 0


def test_pbr_raises_when_pressure_collapses(feed):
    """The full feed through one 1" tube collapses the pressure: pbr raises ValueError mentioning pressure."""
    with pytest.raises(ValueError, match="dropped below"):
        pbr(feed, 100, "b", SCHEDULE_40_ID[1])


def test_pbr_pressure_check_also_isothermal(feed):
    """The pressure check also applies in isothermal mode."""
    with pytest.raises(ValueError, match="dropped below"):
        pbr(feed, 100, "b", SCHEDULE_40_ID[1], isothermal=True)

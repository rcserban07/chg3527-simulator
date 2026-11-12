import pytest
import numpy as np
from units import iI, iD, rhs, pbr, heat_exchanger, compressor
from stream import Stream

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

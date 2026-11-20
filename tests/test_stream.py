import pytest
import numpy as np
from stream import Stream, make_feed
from units import iA, iB, iC, iD, iE, iF, iG, iI


def test_total_flow_rate(a_inert_feed):
    assert a_inert_feed.F_T == 100.0


def test_mole_fraction_of_a(a_inert_feed):
    assert a_inert_feed.y[0] == 0.25


def test_total_mass_flow(a_inert_feed):
    assert a_inert_feed.mass_flow == pytest.approx(4.3545)


def test_stream_copy(a_inert_feed):
    copy = a_inert_feed.copy()
    copy.F[0] = 0
    assert a_inert_feed.F[0] == 25


def test_F_is_float_array():
    s = Stream([1, 2, 3, 4, 5, 6, 7, 8], 600.0, 50e5)
    assert isinstance(s.F, np.ndarray) and s.F.dtype == float


def test_make_feed_flows_from_ratios():
    """F_A=20, E_to_A=2.4 gives B=20 and E=48."""
    stream = make_feed(20, 2.4, 0, 600.0, 50e5)
    assert stream.F[iB] == pytest.approx(20)
    assert stream.F[iE] == pytest.approx(48)


def test_make_feed_B_to_A_ratio(ratio_feed):
    """B_to_A=1.5 with F_A=20 gives B=30."""
    assert ratio_feed.F[iB] == pytest.approx(30)


def test_make_feed_inert_fraction_exact():
    """inert_fraction=0.25 gives y_I = 0.25 exactly."""
    stream = make_feed(20, 2.4, 0.25, 600.0, 50e5, 1.5)
    assert stream.y[iI] == pytest.approx(0.25)


def test_make_feed_zero_inert(ratio_feed):
    """inert_fraction=0 gives no I."""
    assert ratio_feed.F[iI] == pytest.approx(0)


def test_make_feed_has_no_products(ratio_feed):
    """C, D, F and G flows are zero."""
    assert ratio_feed.F[iC] == 0
    assert ratio_feed.F[iD] == 0
    assert ratio_feed.F[iF] == 0
    assert ratio_feed.F[iG] == 0


def test_make_feed_passes_T_and_P(ratio_feed):
    """The Stream has the requested T and P."""
    assert ratio_feed.T == 600.0
    assert ratio_feed.P == 50e5


def test_make_feed_reproduces_base_case(feed):
    """F_A=20, E_to_A=2.4, inert_fraction=30/118 gives the base-case feed [20, 20, 0, 0, 48, 0, 0, 30]."""
    stream = make_feed(20, 2.4, 30 / 118, 600, 50e5)
    assert stream.F == pytest.approx(feed.F)


def test_make_feed_rejects_invalid_inputs():
    """F_A=0, E_to_A=-1, B_to_A=-1, inert_fraction=1.0 and inert_fraction=-0.1 each raise ValueError."""
    with pytest.raises(ValueError, match="F_A"):
        make_feed(0, 2.4, 0.25, 600, 50e5)
    with pytest.raises(ValueError, match="E_to_A"):
        make_feed(20, -1, 0.25, 600, 50e5)
    with pytest.raises(ValueError, match="B_to_A"):
        make_feed(20, 2.4, 0.25, 600, 50e5, -1)
    with pytest.raises(ValueError, match="inert_fraction"):
        make_feed(20, 2.4, 1.0, 600, 50e5)
    with pytest.raises(ValueError, match="inert_fraction"):
        make_feed(20, 2.4, -0.1, 600, 50e5)

import pytest
import numpy as np
from stream import Stream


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

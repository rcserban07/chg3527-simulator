import pytest
from properties import k, kc, delta_h, concentrations


def test_rate_constant_at_650K():
    assert k(650.0) == pytest.approx([557.601, 109.344, 22.0236], rel=1e-4)


def test_kc_at_650K():
    assert kc(650.0) == pytest.approx(0.594, rel=1e-3)


def test_delta_h_at_650K():
    assert delta_h(650.0) == pytest.approx([26893, -74766, -39037], rel=1e-3)


def test_concentration_of_a(a_inert_feed):
    s = a_inert_feed
    assert concentrations(s.F, s.T, s.P)[0] == pytest.approx(0.2506, rel=1e-3)


def test_total_concentration(a_inert_feed):
    s = a_inert_feed
    assert concentrations(s.F, s.T, s.P).sum() == pytest.approx(1.0023, rel=1e-3)

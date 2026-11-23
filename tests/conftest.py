import pytest
import numpy as np
import matplotlib

matplotlib.use("Agg")
from stream import Stream, make_feed
from units import pbr, separator
from flowsheet import run_flowsheet


@pytest.fixture
def a_inert_feed():
    return Stream([25, 0, 0, 0, 0, 0, 0, 75], 600.0, 50e5)


@pytest.fixture
def rhs_state():
    return np.array([20, 20, 2, 8, 48, 3, 0.5, 30, 600.0, 49e5])


@pytest.fixture
def rhs_expected():
    return np.array(
        [
            -5.75418,  # dFA
            -5.75204,  # dFB
            5.58326,  # dFC
            11.5084,  # dFD
            -0.166640,  # dFE
            0.166640,  # dFF
            0.00213926,  # dFG
            0,  # dFI
            -19.2511,  # dTdW
            -12.3514,  # dPdW
        ]
    )


@pytest.fixture(scope="module")
def feed():
    return Stream([20, 20, 0, 0, 48, 0, 0, 30], 600.0, 50e5)


@pytest.fixture(scope="module")
def adiabatic_run(feed):
    return pbr(feed, 100, "b", 0.9)


@pytest.fixture()
def inert():
    return Stream([0, 0, 0, 0, 0, 0, 0, 100], 650.0, 50e5)


@pytest.fixture()
def flow_E_at_300K():
    return Stream([0, 0, 0, 0, 50, 0, 0, 0], 300.0, 50e5)


@pytest.fixture
def separation_of_A(adiabatic_run):
    """Separates A from the reactor outlet; the inlet copy is taken before the call."""
    inlet = adiabatic_run[0]
    inlet_copy = inlet.copy()
    stream_out, stream_separated = separator(inlet, "A")
    return inlet, inlet_copy, stream_out, stream_separated


@pytest.fixture
def pbr_settings():
    return {"W": 100, "catalyst": "b", "D": 0.9}


@pytest.fixture
def hx_settings():
    return {"T_out": 500.0, "utility": "cooling_water"}


@pytest.fixture
def compressor_settings():
    return {"P_out": 50e5}


@pytest.fixture
def separator_settings():
    return {"species": "E", "recovery": 0.99}


@pytest.fixture
def mixer_settings():
    return {"added": Stream([0, 0, 0, 0, 0, 0, 0, 100], 650.0, 50e5)}


@pytest.fixture
def flowsheet_test_run(feed, pbr_settings):
    return run_flowsheet(feed, [("pbr", pbr_settings)])


@pytest.fixture
def economic_separator_settings():
    return {"species": "F", "recovery": 0.99}


@pytest.fixture
def ratio_feed():
    return make_feed(20, 2.4, 0, 600.0, 50e5, 1.5)

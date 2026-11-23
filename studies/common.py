import matplotlib

matplotlib.use("Agg")  # scripts only save files

import math
from pathlib import Path
from constants import CATALYSTS, SCHEDULE_40_ID

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"

TUBE_LENGTH = 3.0  # m, design basis for multitubular reactors

BASE_1 = {  # feasible reference for design 1 (from the optimization)
    "F_A": 61.0,
    "E_to_A": 1.6,
    "inert_fraction": 0.12,
    "T_in": 582.0,
    "W": 400.0,
    "nps": 6,
    "n_tubes": 16,
    "coolant": "cooling_water",
    "catalyst": "b",
}


def tubes_for_length(W, nps, catalyst, L=TUBE_LENGTH):
    """
    Number of Schedule 40 tubes needed to hold W kg of catalyst in tubes about L m long.

    n = ceil(V / (A_tube · L)), with V = W / rho_b and A_tube = pi·D²/4.
    Rounded up, so the actual tubes are slightly shorter than L.
    """
    rho_b = CATALYSTS[catalyst]["rho_c"] * (1 - CATALYSTS[catalyst]["porosity"])
    V = W / rho_b
    A_tube = math.pi * SCHEDULE_40_ID[nps] ** 2 / 4
    return math.ceil(V / (A_tube * L))


REF_1 = {  # reference design for the parameter studies (10" tubes, chosen in study 3)
    **BASE_1,
    "nps": 10,
    "n_tubes": tubes_for_length(BASE_1["W"], 10, BASE_1["catalyst"]),
}

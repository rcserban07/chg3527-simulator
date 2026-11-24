import matplotlib

matplotlib.use("Agg")  # scripts only save files

import math
from pathlib import Path
from constants import CATALYSTS, SCHEDULE_40_ID

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"

FEED_TOTAL = 250.0  # mol/s, the reactor feed cap
TUBE_LENGTH = 3.0  # m, design basis for multitubular reactors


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


def F_A_for_total(E_to_A, inert_fraction, B_to_A=1.0, total=FEED_TOTAL):
    """F_A (mol/s) that gives a total feed of `total` for the given ratios and inert fraction."""
    return total * (1 - inert_fraction) / (1 + B_to_A + E_to_A)


BASE_1 = {  # feasible reference for design 1 (from the optimization)
    "F_A": F_A_for_total(1.6, 0.12),
    "E_to_A": 1.6,
    "B_to_A": 1.0,
    "inert_fraction": 0.12,
    "T_in": 582.0,
    "W": 400.0,
    "nps": 6,
    "n_tubes": 16,
    "coolant": "cooling_water",
    "catalyst": "b",
}

REF_1 = {  # reference design for the parameter studies (10" tubes, chosen in study 3)
    **BASE_1,
    "nps": 10,
    "n_tubes": tubes_for_length(BASE_1["W"], 10, BASE_1["catalyst"]),
}

BEST_2 = {  # Design 2 + D separation, best case from study 4 (wide grids)
    "E_to_A": 1.2,
    "B_to_A": 1.0,
    "inert_fraction": 0.12,
    "catalyst": "b",
    "separate_D": True,
    "T_in": 380.0,
    "T2_in": 380.0,
    "nps1": 12,
    "nps2": 12,
    "W1": 800.0,
    "W2": 2000.0,
    "coolant2": None,
}

FINAL_2 = {
    **BEST_2,
    "W2": 3000.0,
}  # final design: BEST_2 + stopping rule (0.5 % threshold)

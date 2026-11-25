import matplotlib

matplotlib.use("Agg")  # scripts only save files

from pathlib import Path
from designs import (
    FEED_TOTAL,
    TUBE_LENGTH,
    tubes_for_length,
    F_A_for_total,
)  # noqa: F401 (re-exported for the studies)

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"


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
    "T_in": 420.0,
    "T2_in": 460.0,
    "nps1": 12,
    "nps2": 12,
    "W1": 800.0,
    "W2": 2000.0,
    "coolant2": None,
}

BEST_3 = {  # Design 3 + D separation, best case from study 4 (3 beds: 4th bed < 0.5 %)
    "E_to_A": 1.1,
    "B_to_A": 1.0,
    "inert_fraction": 0.12,
    "catalyst": "b",
    "separate_D": True,
    "W_beds": (2000.0, 2000.0, 2000.0),
    "D": 1.2,
    "T_in": 380.0,
    "T_inter": 400.0,
}

# final design: BEST_3 + stopping rule (0.5 %, final_design.py). No step was accepted
# (best: bed 1 catalyst x1.5, +0.16 %), so the final design is BEST_3 itself.
FINAL_3 = dict(BEST_3)

from studies.common import BEST_2, OUTPUTS, F_A_for_total, tubes_for_length
from sweep import sweep, grid
from designs import design_2
from results import export_tables

sets = []
for g in grid(
    coolant2=["cooling_water", None],
    membrane2=[True, False],
):
    p = {**BEST_2, **g}
    p["F_A"] = F_A_for_total(p["E_to_A"], p["inert_fraction"], p["B_to_A"])
    p["n_tubes1"] = tubes_for_length(p["W1"], p["nps1"], p["catalyst"])
    p["n_tubes2"] = tubes_for_length(p["W2"], p["nps2"], p["catalyst"])
    sets.append(p)
df = sweep(design_2, sets)
COLS = [
    "membrane2",
    "coolant2",
    "feasible",
    "max_T",
    "membrane_T",
    "yield_F",
    "F_production",
    "profit",
    "capital",
]
summary = df[COLS].copy()
summary["coolant2"] = summary["coolant2"].fillna("none (adiabatic)")
export_tables({"summary": summary, "full": df}, OUTPUTS / "s5_membrane" / "table.xlsx")
print(df[COLS])

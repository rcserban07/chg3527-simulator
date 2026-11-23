from studies.common import REF_1, OUTPUTS, F_A_for_total
from sweep import sweep
from designs import design_1
from results import export_tables, plot_sweep

RATIOS = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 2.8, 3.2]
sets = []
for coolant in ["cooling_water", "refrigerant"]:
    for r in RATIOS:
        F_A = F_A_for_total(r, REF_1["inert_fraction"], REF_1["B_to_A"])
        sets.append({**REF_1, "F_A": F_A, "E_to_A": r, "coolant": coolant})
df = sweep(design_1, sets)
export_tables({"E_to_A": df}, OUTPUTS / "s2_E_A_ratio" / "table.xlsx")
plot_sweep(
    df,
    "E_to_A",
    OUTPUTS / "s2_E_A_ratio" / "figure.png",
    x_label="E/A molar ratio (-)",
    group="coolant",
)
print(
    df[
        [
            "E_to_A",
            "F_A",
            "coolant",
            "n_tubes",
            "feasible",
            "max_T",
            "yield_F",
            "profit",
        ]
    ]
)

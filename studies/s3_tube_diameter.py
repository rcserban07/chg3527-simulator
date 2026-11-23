from studies.common import BASE_1, OUTPUTS, tubes_for_length
from sweep import sweep
from designs import design_1
from results import export_tables, plot_sweep

NPS_VALUES = [1, 1.5, 2, 3, 4, 6, 8, 10, 12, 14, 16]
sets = []
for coolant in ["cooling_water", "refrigerant"]:
    for nps in NPS_VALUES:
        n = tubes_for_length(BASE_1["W"], nps, BASE_1["catalyst"])
        sets.append({**BASE_1, "nps": nps, "coolant": coolant, "n_tubes": n})
df = sweep(design_1, sets)
export_tables({"tube_diameter": df}, OUTPUTS / "s3_tube_diameter" / "table.xlsx")
plot_sweep(
    df,
    "nps",
    OUTPUTS / "s3_tube_diameter" / "figure.png",
    x_label="Tube size (NPS, in)",
    group="coolant",
)
print(df[["nps", "coolant", "n_tubes", "feasible", "max_T", "yield_F", "profit"]])

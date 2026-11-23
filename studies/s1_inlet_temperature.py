from studies.common import REF_1, OUTPUTS
from sweep import sweep
from designs import design_1
from results import export_tables, plot_sweep

TEMPERATURES = list(range(480, 641, 10))
sets = []
for coolant in ["cooling_water", "refrigerant"]:
    for temperature in TEMPERATURES:
        sets.append({**REF_1, "T_in": temperature, "coolant": coolant})
df = sweep(design_1, sets)
export_tables({"T_in": df}, OUTPUTS / "s1_inlet_temperature" / "table.xlsx")
plot_sweep(
    df,
    "T_in",
    OUTPUTS / "s1_inlet_temperature" / "figure.png",
    x_label="Inlet temperature (K)",
    group="coolant",
)
print(df[["T_in", "coolant", "n_tubes", "feasible", "max_T", "yield_F", "profit"]])

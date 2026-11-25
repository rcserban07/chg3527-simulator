from studies.common import (
    REF_1,
    OUTPUTS,
    F_A_for_total,
    tubes_for_length,
)
import pandas as pd
import matplotlib.pyplot as plt
from sweep import sweep, grid
from designs import design_1, design_2, design_3
from results import export_tables
from stopping import beds_by_rule

OUT = OUTPUTS / "s4_design_comparison"

# not all designs have the keys in REF_1
FEED = {key: REF_1[key] for key in ("E_to_A", "B_to_A", "inert_fraction", "catalyst")}

sets_1 = []
for g in grid(
    nps=[8, 12, 16, 20, 24],
    T_in=[380, 420, 460, 500],
    E_to_A=[1.0, 1.2, 1.4, 1.6],
    W=[600, 1000, 2000],
):
    p = {**REF_1, **g}
    p["F_A"] = F_A_for_total(p["E_to_A"], p["inert_fraction"], p["B_to_A"])
    p["n_tubes"] = tubes_for_length(p["W"], p["nps"], p["catalyst"])
    sets_1.append(p)
d1 = sweep(design_1, sets_1)

sets_2 = []
for separate, total in [(False, 230.0), (True, 250.0)]:
    for g in grid(
        nps1=[8, 10, 12],
        coolant2=["cooling_water", None],
        T_in=[380, 420, 460],
        T2_in=[380, 420, 460],
        W1=[400, 800],
        W2=[600, 2000],
        E_to_A=[1.0, 1.1, 1.2, 1.4, 1.6],
    ):
        p = {**FEED, **g, "nps2": 12, "separate_D": separate}
        p["F_A"] = F_A_for_total(
            p["E_to_A"], p["inert_fraction"], p["B_to_A"], total=total
        )
        p["n_tubes1"] = tubes_for_length(p["W1"], p["nps1"], p["catalyst"])
        p["n_tubes2"] = tubes_for_length(p["W2"], p["nps2"], p["catalyst"])
        sets_2.append(p)
d2 = sweep(design_2, sets_2)

sets_3 = []
for separate, total in [(False, 240.0), (True, 250.0)]:
    for g in grid(
        n_beds=[2, 3, 4],
        D=[0.9, 1.2],
        T_in=[380, 420, 460, 500],
        T_inter=[400, 440, 480, 520],
        E_to_A=[1.0, 1.1, 1.2, 1.4, 1.6],
    ):
        n = g.pop("n_beds")
        p = {**FEED, **g, "W_beds": tuple([2000.0] * n), "separate_D": separate}
        p["F_A"] = F_A_for_total(
            p["E_to_A"], p["inert_fraction"], p["B_to_A"], total=total
        )
        sets_3.append(p)
d3 = sweep(design_3, sets_3)
d3["n_beds"] = d3["W_beds"].apply(len)
d3["W_beds"] = d3["W_beds"].astype(str)


def best(df, name):
    """Highest-profit feasible row; ties broken by lowest capital."""
    feasible = df[df["feasible"]]
    if feasible.empty:
        raise ValueError(
            f"No feasible run for {name}: widen its grid or check its feed total."
        )
    feasible = feasible.assign(profit_rounded=(feasible["profit"] / 1e5).round())
    return feasible.sort_values(
        ["profit_rounded", "capital"], ascending=[False, True]
    ).iloc[0]


cases = [
    ("Design 1", d1),
    ("Design 2", d2[~d2["separate_D"]]),
    ("Design 2 + D sep.", d2[d2["separate_D"]]),
    (
        "Design 3",
        beds_by_rule(d3[~d3["separate_D"]]),
    ),  # bed count: stopping rule (0.5 %)
    ("Design 3 + D sep.", beds_by_rule(d3[d3["separate_D"]])),
]

# best profit per bed count, to show the bed-count choice
beds = (
    d3[d3["feasible"]].groupby(["separate_D", "n_beds"])["profit"].max().reset_index()
)
beds["gain (%)"] = 100 * beds.groupby("separate_D")["profit"].pct_change()
KEY = [
    "profit",
    "yield_F",
    "selectivity_FG",
    "y_C",
    "max_T",
    "F_production",
    "catalyst_kg",
    "capital",
]

rows = []
for name, df in cases:
    row = best(df, name)[KEY]
    row["case"] = name
    rows.append(row)
comparison = pd.DataFrame(rows)[["case"] + KEY]

export_tables(
    {
        "design_1": d1,
        "design_2": d2,
        "design_3": d3,
        "beds": beds,
        "comparison": comparison,
    },
    OUT / "table.xlsx",
)
print(comparison.round(4).to_string())
print(beds.round(3).to_string())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

bars = ax1.bar(comparison["case"], comparison["profit"] / 1e6)
ax1.bar_label(bars, fmt="%.0f")
ax1.set_ylabel("Profit (M$/yr)")

bars = ax2.bar(comparison["case"], 650 - comparison["max_T"])
ax2.bar_label(bars, fmt="%.0f")
ax2.set_ylabel("Margin below 650 K (K)")

for ax in (ax1, ax2):
    ax.tick_params(axis="x", rotation=20)

fig.tight_layout()
fig.savefig(OUT / "figure.png", dpi=200)

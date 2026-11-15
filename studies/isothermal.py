"""Isothermal PBR with pressure drop at 550, 600 and 650 K (test feed, catalyst b, D = 0.9 m)."""

import matplotlib.pyplot as plt
from stream import Stream
from units import pbr
from results import sol_to_dataframe, export_tables
from constants import SPECIES

F_columns = [f"F_{s}" for s in SPECIES]
tables = {}
for T in (550.0, 600.0, 650.0):
    feed = Stream([20, 20, 0, 0, 48, 0, 0, 30], T, 50e5)
    _, sol, _ = pbr(feed, 80, "b", 0.9, isothermal=True)
    df = sol_to_dataframe(sol)
    df["y_C"] = df["F_C"] / df[F_columns].sum(axis=1)
    tables[f"{T:.0f} K"] = df

export_tables(tables, "../outputs/isothermal_results.xlsx")

# isothermal_profiles_600K
fig, ax = plt.subplots()
df = tables["600 K"]
for s in ("A", "C", "F", "G"):
    ax.plot(df["W_kg"], df[f"F_{s}"], label=s)
ax.set_xlabel("Catalyst mass W (kg)")
ax.set_ylabel("Molar flow (mol/s)")
ax.set_title("Isothermal PBR, 600 K")
ax.legend()
fig.savefig("../outputs/isothermal_profiles_600K.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# isothermal_F_G_vs_T
fig, ax = plt.subplots()
for name, df in tables.items():
    ax.plot(
        df["W_kg"].iloc[1:],
        df["F_F"].iloc[1:] / df["F_G"].iloc[1:],
        label=f"Selectivity at {name}",
    )
ax.set_ylim(0, 50)
ax.set_xlabel("Catalyst mass W (kg)")
ax.set_ylabel("Selectivity F/G (–)")
ax.set_title("Isothermal PBR at various temperatures")
ax.legend()
fig.savefig("../outputs/isothermal_F_G_vs_T.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# isothermal_pressure
fig, ax = plt.subplots()
for name, df in tables.items():
    ax.plot(
        df["W_kg"], (df["P_bar"].iloc[0] - df["P_bar"]) * 1000, label=f"ΔP at {name}"
    )
ax.set_xlabel("Catalyst mass W (kg)")
ax.set_ylabel("Pressure drop (mbar)")
ax.set_title("Pressure drop in isothermal PBR at various temperatures")
ax.legend()
fig.savefig("../outputs/isothermal_pressure.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# y_C_isothermal
fig, ax = plt.subplots()
for name, df in tables.items():
    ax.plot(df["W_kg"], df["y_C"] * 100, label=f"%C at {name}")
ax.axhline(1.0, color="k", linestyle=":", label="1% limit")
ax.set_xlabel("Catalyst mass W (kg)")
ax.set_ylabel("C (mol %) in total flow")
ax.set_title("C content along the bed")
ax.legend()
fig.savefig("../outputs/y_C_isothermal.png", dpi=200, bbox_inches="tight")
plt.close(fig)

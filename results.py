import pandas as pd
from constants import SPECIES
from pathlib import Path
import matplotlib.pyplot as plt


def sol_to_dataframe(sol):
    """
    Converts a pbr solution into a table, one row per stored point along the bed.

    Arguments:
        sol: solve_ivp result from pbr (sol.t = W in kg, sol.y = state, 10 x n)

    Returns:
        pandas DataFrame with columns W_kg, F_A ... F_I (mol/s), T_K, P_Pa, P_bar
    """
    columns = [f"F_{s}" for s in SPECIES] + ["T_K", "P_Pa"]
    df = pd.DataFrame(sol.y.T, columns=columns)
    df.insert(0, "W_kg", sol.t)
    df["P_bar"] = df["P_Pa"] / 1e5

    return df


def export_tables(tables, path):
    """
    Writes several tables to one Excel file, one sheet per table.

    Arguments:
        tables: dict of sheet name -> DataFrame
        path: output file path (.xlsx); folders are created if missing
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(path) as writer:
        for name, df in tables.items():
            df.to_excel(writer, sheet_name=name, index=False)


PANELS = [
    # (column, axis label, scale factor, limit line or None)
    ("yield_F", "Yield of F (-)", 1, None),
    ("selectivity_FG", "F/G selectivity (-)", 1, None),
    ("y_C", "$y_C$ at outlet (%)", 100, 1.0),
    ("max_T", "Peak T (K)", 1, 650.0),
    ("catalyst_kg", "Catalyst (kg)", 1, None),
    ("profit", "Profit (M\\$/yr)", 1e-6, None),
]

NICE_NAMES = {
    "cooling_water": "Cooling water",
    "refrigerant": "Refrigerant",
    "coolant": "Coolant",
    "nps": "Tube size (NPS, in)",
}


def plot_sweep(df, x, path, x_label=None, group=None):
    """
    Saves the standard 6-panel case-study figure.

    Arguments:
        df: DataFrame from sweep()
        x: column name of the swept parameter (x axis of every panel)
        path: where to save the PNG (folders are created if needed)
        x_label: x axis label (default: x)
        group: optional column name; one line per value of that column (e.g. "coolant")

    Panels: yield of F, F/G selectivity, y_C (with the 1 % limit), peak T (with the 650 K limit),
    catalyst mass, profit. Filled markers = feasible design, hollow markers = infeasible.
    Rows whose run failed (error is not None) are left out.

    Returns:
        the matplotlib Figure
    """
    ok = df[df["error"].isna()]
    groups = [(None, ok)] if group is None else ok.groupby(group)
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(10, 10))
    for ax, (col, label, scale, limit) in zip(axes.flat, PANELS):
        for value, sub in groups:
            sub = sub.sort_values(x)
            line_label = None if group is None else NICE_NAMES.get(value, str(value))
            (line,) = ax.plot(sub[x], sub[col] * scale, marker="o", label=line_label)
            bad = sub[~sub["feasible"].astype(bool)]
            ax.plot(
                bad[x],
                bad[col] * scale,
                "o",
                markerfacecolor="white",
                color=line.get_color(),
            )
        if limit is not None:
            ax.axhline(limit, linestyle="--", color="grey")
        ax.set_ylabel(label)
    if group is not None:
        axes[0, 0].legend(title=NICE_NAMES.get(group, group), alignment="left")
    for ax in axes[2]:
        ax.set_xlabel(x_label or x)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")

    return fig

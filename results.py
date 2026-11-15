import pandas as pd
from constants import SPECIES
from pathlib import Path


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

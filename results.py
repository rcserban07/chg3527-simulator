import pandas as pd
from constants import SPECIES
from pathlib import Path
import matplotlib.pyplot as plt
from constraints import check_constraints
from metrics import performance
from economics import capital_cost, annual_economics

F_COLUMNS = [f"F_{s}" for s in SPECIES]


def sol_to_dataframe(sol):
    """
    Converts a pbr solution into a table, one row per stored point along the bed.

    Arguments:
        sol: solve_ivp result from pbr (sol.t = W in kg, sol.y = state, 10 x n)

    Returns:
        pandas DataFrame with columns W_kg, F_A ... F_I (mol/s), T_K, P_Pa, P_bar
    """
    columns = F_COLUMNS + ["T_K", "P_Pa"]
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


def system_profile(result):
    """
    Profiles of every packed bed of a flowsheet, stitched end to end for the whole reactor system.

    Arguments:
        result: FlowsheetResult

    Returns:
        pandas DataFrame, one row per stored point, with columns:
            bed (1, 2, ...), W_cum_kg (cumulative catalyst mass, all tubes, from the first bed inlet),
            F_A ... F_I (mol/s, whole reactor), T_K, P_bar, y_C (-)

    Notes:
        - sol of each bed describes one tube: flows and W are multiplied by n_tubes, T and P are not
        - steps between beds (heat exchangers, separators, mixers) have no catalyst; they show up as
          a jump between the last row of one bed and the first row of the next
    """
    tables = []
    offset = 0.0
    bed = 0
    for record in result.records:
        if record["name"] == "pbr":
            bed += 1
            n = record["info"]["n_tubes"]
            df = sol_to_dataframe(record["info"]["sol"])
            df[F_COLUMNS] = df[F_COLUMNS] * n
            df["W_cum_kg"] = offset + df["W_kg"] * n
            df["bed"] = bed
            df["y_C"] = df["F_C"] / df[F_COLUMNS].sum(axis=1)
            tables.append(df)
            offset += record["info"]["W_total"]
    stack = pd.concat(tables, ignore_index=True)

    return stack[["bed", "W_cum_kg"] + F_COLUMNS + ["T_K", "P_bar", "y_C"]]


def plot_system_profile(result, path, species=("A", "B", "C", "D", "E", "F", "G")):
    """
    Saves a 4-panel profile figure of the whole reactor system against cumulative catalyst mass.

    Panels: molar flows of the chosen species, temperature (with the 650 K limit),
    pressure (bar), y_C (%, with the 1 % limit). Dotted vertical lines mark the boundaries
    between beds, where the heat exchanger, separator and/or mixer act.

    Returns:
        the matplotlib Figure
    """
    prof = system_profile(result)
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(11, 8))
    ax_F, ax_T = axes[0, 0], axes[0, 1]
    ax_P, ax_C = axes[1, 0], axes[1, 1]
    for bed, sub in prof.groupby("bed"):
        W = sub["W_cum_kg"]

        for i, s in enumerate(species):
            ax_F.plot(
                W, sub[f"F_{s}"], color=f"C{i}", label=f"$F_{s}$" if bed == 1 else None
            )

        ax_T.plot(W, sub["T_K"], color="C0")
        ax_P.plot(W, sub["P_bar"], color="C0")
        ax_C.plot(W, sub["y_C"] * 100, color="C0")

        if bed < prof["bed"].max():
            boundary = W.iloc[-1]
            for ax in axes.flat:
                ax.axvline(boundary, linestyle=":", color="grey")

    ax_T.axhline(650.0, linestyle="--", color="grey")
    ax_C.axhline(1.0, linestyle="--", color="grey")

    ax_F.set_ylabel("Molar flow (mol/s)")
    ax_T.set_ylabel("Temperature (K)")
    ax_P.set_ylabel("Pressure (bar)")
    ax_C.set_ylabel("$y_C$ (%)")
    ax_F.legend(ncol=2, fontsize="small")
    for ax in (ax_P, ax_C):
        ax.set_xlabel("Cumulative catalyst mass (kg)")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")

    return fig


def stream_table(result):
    """
    Outlet of every step of a flowsheet, plus the stream each separator removes.

    Returns:
        pandas DataFrame, one row per step, with columns:
            step (1, 2, ...), unit, T_K, P_bar, F_total (mol/s), F_A ... F_I (mol/s, outlet),
            removed_species, removed_flow (mol/s), removed_to ("sold" or "recycled")
        the removed_* columns are empty for steps that are not separators
    """
    rows = []
    for i, record in enumerate(result.records, start=1):
        out = record["outlet"]
        row = {
            "step": i,
            "unit": record["name"],
            "T_K": out.T,
            "P_bar": out.P / 1e5,
            "F_total": out.F_T,
            **{f"F_{s}": f for s, f in zip(SPECIES, out.F)},
        }
        if record["name"] == "separator":
            row.update(
                removed_species=record["settings"]["species"],
                removed_flow=record["info"]["separated"].F_T,
                removed_to="recycled" if record["info"]["recycle"] else "sold",
            )
        else:
            row.update(removed_species=None, removed_flow=None, removed_to=None)

        rows.append(row)

    return pd.DataFrame(rows)


PARAM_UNITS = (
    {  # units shown in the parameters sheet of export_design ("-" if not listed)
        "F_A": "mol/s",
        "E_inject": "mol/s",
        "T_in": "K",
        "T2_in": "K",
        "T_inter": "K",
        "P_in": "Pa",
        "W": "kg",
        "W1": "kg",
        "W2": "kg",
        "W_beds": "kg",
        "nps": "in",
        "nps1": "in",
        "nps2": "in",
        "D": "m",
    }
)


def _cell(v):
    """Value as it should appear in an Excel cell: yes/no for booleans, "none" for None, text for tuples."""
    if isinstance(v, bool):  # before numbers: True is also an int in Python
        return "yes" if v else "no"
    if v is None:
        return "none"
    if isinstance(v, tuple):
        return str(v)
    return v


def design_tables(design, result):
    """
    Every result table of one design run, as used by export_design and the notebook.

    Returns:
        dict of sheet name -> DataFrame, in this order:
        parameters   every design parameter (name, value, unit)
        constraints  each constraint: name, value, limit, ok
        performance  conversion, yield, selectivity, y_C, production, catalyst
        economics    annual figures ($/yr, kg/yr) and capital costs ($)
        streams      stream_table(result)
        profile      system_profile(result)
    """
    checks = check_constraints(result, design.feed, design.n_trains)
    metrics = performance(result, design.feed, design.n_trains)
    capital = capital_cost(result, design.n_trains)
    annual_data = annual_economics(result, design.feed, design.n_trains)
    parameters = pd.DataFrame(
        [(k, _cell(v), PARAM_UNITS.get(k, "-")) for k, v in design.params.items()],
        columns=["name", "value", "unit"],
    )
    constraints = pd.DataFrame(
        [(name, c["value"], c["limit"], c["ok"]) for name, c in checks.items()],
        columns=["constraint", "value", "limit", "ok"],
    )
    performance_table = pd.DataFrame(
        list(metrics.items()), columns=["quantity", "value"]
    )
    annual = pd.DataFrame(list(annual_data.items()), columns=["quantity", "value"])
    capital_rows = pd.DataFrame(
        [("capital: " + k, v) for k, v in capital.items()],
        columns=["quantity", "value"],
    )
    economics = pd.concat([annual, capital_rows], ignore_index=True)

    return {
        "parameters": parameters,
        "constraints": constraints,
        "performance": performance_table,
        "economics": economics,
        "streams": stream_table(result),
        "profile": system_profile(result),
    }


def export_design(design, result, path):
    """
    Writes everything about one design run to an Excel workbook, one sheet per table of design_tables.

    Sheets: parameters, constraints, performance, economics, streams, profile
    """
    export_tables(design_tables(design, result), path)

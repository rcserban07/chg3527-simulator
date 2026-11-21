import pandas as pd
from itertools import product
from flowsheet import run_flowsheet
from constraints import check_constraints, all_satisfied
from metrics import performance
from economics import capital_cost, annual_economics


def evaluate(design):
    """
    Runs one Design and summarizes it as a flat dict (one table row).

    Returns:
        dict with:
            - every parameter in design.params
            - the metrics from performance() (conversion_A, yield_F, ...)
            - every constraint: its value under its own name (e.g. "max_T")
              and its pass/fail as "ok_<name>" (e.g. "ok_max_T")
            - "feasible": True if every constraint passes
            - profit, revenue, raw_materials, C_disposal, C_kg_per_yr, E_lost_kg_per_yr
            - "capital": total capital cost
            - "error": None, or the error message if the run failed

    Notes:
        - a run that raises ValueError or RuntimeError (e.g. pressure collapse, T above 650 K
          at an inlet) is an infeasible design, not a crash: the row keeps the parameters,
          "feasible" is False, and "error" holds the message
    """
    row = dict(design.params)

    try:
        result = run_flowsheet(design.feed, design.steps)
        checks = check_constraints(result, design.feed, design.n_trains)
        metrics = performance(result, design.feed, design.n_trains)
        capital = capital_cost(result, design.n_trains)
        annual_data = annual_economics(result, design.feed, design.n_trains)
    except (ValueError, RuntimeError) as e:
        row["feasible"] = False
        row["error"] = str(e)
        return row

    row.update(metrics)
    for name, check in checks.items():
        row[name] = check["value"]
        row["ok_" + name] = check["ok"]
    row["feasible"] = all_satisfied(checks)
    row["capital"] = capital["total"]
    row.update(annual_data)
    row["error"] = None

    return row


def sweep(design_function, param_sets):
    """
    Builds and evaluates one design per parameter set.

    Arguments:
        design_function: design_1, design_2 or design_3
        param_sets: list of dicts, each overriding the design's defaults (see grid())

    Returns:
        pandas DataFrame, one row per parameter set, in the same order

    Raises:
        ValueError if a parameter name is unknown (raised while building, before any run)
    """
    rows = []

    for params in param_sets:
        case = design_function(params)
        rows.append(evaluate(case))

    return pd.DataFrame(rows)


def grid(**values):
    """
    All combinations of parameter values, as a list of dicts for sweep().

    Example:
        grid(nps=[2, 4], coolant=["cooling_water", "refrigerant"])
        → [{"nps": 2, "coolant": "cooling_water"}, {"nps": 2, "coolant": "refrigerant"},
           {"nps": 4, "coolant": "cooling_water"}, {"nps": 4, "coolant": "refrigerant"}]
    """
    names = list(values)
    lists = values.values()
    combos = list(product(*lists))
    return [dict(zip(names, combo)) for combo in combos]

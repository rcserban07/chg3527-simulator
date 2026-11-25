"""
Final design: design 3 + D separation, refined from the best case of study 4 (BEST_3) with the
stopping rule (stopping.py): each round tries each bed's catalyst x1.5, T_in -20 K and
T_inter -20 K, and accepts the best step only if it raises the profit by more than 0.5 %.
"""

import pandas as pd
from studies.common import BEST_3, OUTPUTS
from designs import design_3
from simulator import prepare
from sweep import evaluate
from stopping import stopping_rule
from results import export_tables, plot_system_profile, export_design
from flowsheet import run_flowsheet

OUT = OUTPUTS / "final_design"
CATALYST_FACTOR = 1.5
T_STEP = 20.0  # K
T_MIN = 380.0  # K, same lower limit as study 4


def build(p):
    """Design 3 built from p, with F_A (total feed 250 mol/s) added by prepare()."""
    return design_3(prepare("design_3", p))


def run(p):
    """evaluate() row of design 3 built from p."""
    return evaluate(build(p))


def candidates(p):
    """
    Steps tried from p: each bed's catalyst x1.5 (one candidate per bed), T_in -20 K and
    T_inter -20 K (only if they stay >= T_MIN). Returns a list of (label, new_params); never modifies p.
    """
    out = []
    for i in range(len(p["W_beds"])):
        W = list(p["W_beds"])  # a new list: p["W_beds"] is not changed
        W[i] *= CATALYST_FACTOR
        out.append((f"W bed {i + 1} -> {W[i]:.0f} kg", {**p, "W_beds": tuple(W)}))
    for key in ("T_in", "T_inter"):
        T = p[key] - T_STEP
        if T >= T_MIN:
            out.append((f"{key} -> {T:.0f} K", {**p, key: T}))
    return out


if __name__ == "__main__":
    p, profit, log = stopping_rule(run, BEST_3, candidates)

    export_tables({"stopping_rule": pd.DataFrame(log)}, OUT / "stopping_rule.xlsx")
    print(pd.DataFrame(log).round(3).to_string())
    print(f"Start (BEST_3): {run(BEST_3)['profit'] / 1e6:,.2f} M$/yr")
    print(f"Final: {profit / 1e6:,.2f} M$/yr")
    print("Final parameters (copy into FINAL_3 in common.py):")
    print({k: p[k] for k in ("W_beds", "D", "T_in", "T_inter", "E_to_A")})

    final = build(p)
    result = run_flowsheet(final.feed, final.steps)
    plot_system_profile(result, OUT / "profile.png")
    export_design(final, result, OUT / "final_design.xlsx")

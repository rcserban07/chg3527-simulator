"""
Assumptions:
    1. A product earns revenue only if it is separated at 99%. It's a hard requirement for D & G, and applying it to F is consistent (unpurified F can't be sold).
    2. Raw materials represents everything bought, including streams added by the mixer.
    3. C costs $2.50/kg to dispose of, for all C leaving the plant, in any stream.
    4. Annual profit = (revenue - raw materials - C disposal) × 31,536,000 s/yr × n_trains
"""

from constants import (
    CATALYSTS,
    PBR_COST_PER_M3,
    JACKET_COST,
    MEMBRANE_COST_PER_M2,
    HX_COST,
    COMPRESSOR_COST,
    SEPARATOR_COST,
)


def capital_cost(result, n_trains=1):
    """
    One-time equipment and catalyst cost of a design.

    Arguments:
        result: FlowsheetResult of one train
        n_trains: number of identical parallel trains

    Returns:
        dict with keys "catalyst", "reactors", "jackets", "membranes",
        "heat_exchangers", "compressors", "separators" (each in $, all trains)
        and "total" ($)

    Notes:
        - catalyst mass and reactor volume use W_used (where the bed actually stopped)
        - mixers are assumed to have no cost (none is given)
    """
    costs = {
        "catalyst": 0.0,
        "reactors": 0.0,
        "jackets": 0.0,
        "membranes": 0.0,
        "heat_exchangers": 0.0,
        "compressors": 0.0,
        "separators": 0.0,
    }

    for record in result.records:
        name = record["name"]
        settings = record["settings"]
        if name == "pbr":

            catalyst = settings["catalyst"]
            W_used = record["info"]["W_used"]
            rho_b = CATALYSTS[catalyst]["rho_c"] * (1 - CATALYSTS[catalyst]["porosity"])
            volume = W_used / rho_b
            area = (4 * volume) / settings["D"]  # lateral area π·D·L = 4V/D
            costs["catalyst"] += CATALYSTS[catalyst]["cost"] * W_used
            costs["reactors"] += volume * PBR_COST_PER_M3

            if settings.get("U", 0) > 0:
                costs["jackets"] += JACKET_COST

            if settings.get("membrane", False):
                costs["membranes"] += area * MEMBRANE_COST_PER_M2

        elif name == "hx":
            costs["heat_exchangers"] += HX_COST

        elif name == "compressor":
            costs["compressors"] += COMPRESSOR_COST

        elif name == "separator":
            costs["separators"] += SEPARATOR_COST

    for key in costs:
        costs[key] *= n_trains

    total_cost = sum(costs.values())

    return {**costs, "total": total_cost}

"""
Assumptions:
    1. A product earns revenue only if it is separated at 99%. It's a hard requirement for D & G, and applying it to F is consistent (unpurified F can't be sold).
    2. Raw materials represents everything bought, including streams added by the mixer.
    3. C costs $2.50/kg to dispose of, for all C leaving the plant, in any stream.
    4. Annual profit = (revenue - raw materials - C disposal) × 31,536,000 s/yr × n_trains
    5. Recycled A/E (separator with recycle=True) is assumed pure and returned to the reactor inlet;
    the recycle loop is not simulated. The feed passed to run_flowsheet is the reactor inlet
    (fresh + recycled); fresh A/E bought = feed + mixer-added - recycled.
    6. Utilities (cooling water, refrigerant, steam, molten salts) are free, since no prices are given.
"""

from constants import (
    CATALYSTS,
    PBR_COST_PER_M3,
    JACKET_COST,
    MEMBRANE_COST_PER_M2,
    HX_COST,
    COMPRESSOR_COST,
    SEPARATOR_COST,
    SPECIES,
    OPERATING_HOURS_PER_YEAR,
    M,
    PRICE,
)
from units import iC, iE

SELLABLE = [SPECIES.index(s) for s in ("D", "F", "G")]
BOUGHT = [SPECIES.index(s) for s in ("A", "E")]
SECONDS_PER_YEAR = OPERATING_HOURS_PER_YEAR * 3600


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
        - mixers are assumed to have no cost (none is given)
        - catalyst mass and reactor volume use W_total (all tubes of the reactor)
        - one jacket per reactor (shell), regardless of the number of tubes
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
            W_total = record["info"]["W_total"]
            rho_b = CATALYSTS[catalyst]["rho_c"] * (1 - CATALYSTS[catalyst]["porosity"])
            volume = W_total / rho_b
            area = (4 * volume) / settings["D"]  # lateral area π·D·L = 4V/D
            costs["catalyst"] += CATALYSTS[catalyst]["cost"] * W_total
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


def annual_economics(result, feed, n_trains=1):
    """
    Annual operating economics and environmental figures of a design.

    Arguments:
        result: FlowsheetResult of one train
        feed: feed Stream of one train
        n_trains: number of identical parallel trains

    Returns:
        dict ($/yr and kg/yr, all trains):
            "revenue": sales of D, F, G recovered by separators
            "raw_materials": fresh A and E bought (feed + mixer-added - recycled)
            "C_disposal": disposal cost of all C leaving the plant
            "profit": revenue - raw_materials - C_disposal
            "C_kg_per_yr": C leaving the plant
            "E_lost_kg_per_yr": unreacted E leaving the plant

    Notes:
        - products are sold only if separated (99% purity requirement)
        - capital cost is reported separately (see capital_cost)
    """

    annual_data = {
        "revenue": 0.0,
        "raw_materials": 0.0,
        "C_disposal": 0.0,
        "profit": 0.0,
        "C_kg_per_yr": 0.0,
        "E_lost_kg_per_yr": 0.0,
    }

    for stream in result.separated:
        annual_data["revenue"] += stream.F[SELLABLE] @ (M * PRICE)[SELLABLE]

    bought = feed.F.copy()
    for record in result.records:
        if record["name"] == "mixer":
            bought += record["settings"]["added"].F
    for stream in result.recycled:
        bought -= stream.F
    annual_data["raw_materials"] = bought[BOUGHT] @ (M * PRICE)[BOUGHT]

    C_out = 0.0
    for stream in result.separated:
        C_out += stream.F[iC]
    C_out += result.product.F[iC]
    C_kg_per_s = C_out * M[iC]
    annual_data["C_disposal"] = C_kg_per_s * (-PRICE[iC])
    annual_data["C_kg_per_yr"] = C_kg_per_s

    E_out = 0.0
    for stream in result.separated:
        E_out += stream.F[iE]
    E_out += result.product.F[iE]
    E_kg_per_s = E_out * M[iE]
    annual_data["E_lost_kg_per_yr"] = E_kg_per_s

    annual_data["profit"] = (
        annual_data["revenue"]
        - annual_data["raw_materials"]
        - annual_data["C_disposal"]
    )
    for key in annual_data:
        annual_data[key] *= n_trains * SECONDS_PER_YEAR

    return annual_data

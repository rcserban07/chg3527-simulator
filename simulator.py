"""
Entry point of the simulator: build and run a design from user-level inputs.

The design functions (designs.py) need the flow of A and the number of tubes explicitly.
prepare() fills those in with the sizing rules used in all the case studies:
    - F_A such that the total reactor feed equals feed_total (default 250 mol/s, the cap)
    - the number of Schedule 40 tubes such that each tube is about tube_length long (default 3 m)
simulate() then builds the design and runs it.
"""

from designs import (
    design_1,
    design_2,
    design_3,
    DESIGN_1_DEFAULTS,
    DESIGN_2_DEFAULTS,
    DESIGN_3_DEFAULTS,
    FEED_TOTAL,
    TUBE_LENGTH,
    F_A_for_total,
    tubes_for_length,
)
from flowsheet import run_flowsheet

DESIGNS = {
    "design_1": (design_1, DESIGN_1_DEFAULTS),
    "design_2": (design_2, DESIGN_2_DEFAULTS),
    "design_3": (design_3, DESIGN_3_DEFAULTS),
}


def prepare(design_name, params=None, feed_total=FEED_TOTAL, tube_length=TUBE_LENGTH):
    """
    Completes design parameters with the sizing rules used in the case studies.

    Arguments:
        design_name: "design_1", "design_2" or "design_3"
        params: dict overriding the design's defaults (None = all defaults)
        feed_total: total reactor feed (mol/s) used to set F_A
        tube_length: tube length (m) used to set the number of tubes of multitubular beds

    Returns:
        new dict of parameters, with (unless already given in params):
            F_A for every design;
            n_tubes for design 1; n_tubes1 and n_tubes2 for design 2 (design 3 has no tubes)

    Raises:
        ValueError if design_name is unknown
        (unknown parameter names are rejected later, by the design function)
    """
    if design_name not in DESIGNS:
        raise ValueError(
            f"Unknown design '{design_name}'. Must be one of {list(DESIGNS)}"
        )
    _, defaults = DESIGNS[design_name]
    p = dict(params or {})
    merged = {**defaults, **p}  # every value the design will use, to size it

    if "F_A" not in p:
        p["F_A"] = F_A_for_total(
            merged["E_to_A"],
            merged["inert_fraction"],
            merged["B_to_A"],
            total=feed_total,
        )
    if design_name == "design_1" and "n_tubes" not in p:
        p["n_tubes"] = tubes_for_length(
            merged["W"], merged["nps"], merged["catalyst"], tube_length
        )
    if design_name == "design_2":
        if "n_tubes1" not in p:
            p["n_tubes1"] = tubes_for_length(
                merged["W1"], merged["nps1"], merged["catalyst"], tube_length
            )
        if "n_tubes2" not in p:
            p["n_tubes2"] = tubes_for_length(
                merged["W2"], merged["nps2"], merged["catalyst"], tube_length
            )
    return p


def simulate(design_name, params=None, feed_total=FEED_TOTAL, tube_length=TUBE_LENGTH):
    """
    Builds a design with prepare() and runs its flowsheet.

    Arguments: same as prepare()

    Returns:
        (Design, FlowsheetResult)

    Raises:
        ValueError for an unknown design or parameter name, or an infeasible run
        (e.g. pressure collapse, inlet above 650 K)
    """
    p = prepare(design_name, params, feed_total, tube_length)
    function, _ = DESIGNS[design_name]
    design = function(p)
    return design, run_flowsheet(design.feed, design.steps)

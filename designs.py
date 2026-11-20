from dataclasses import dataclass
from stream import Stream, make_feed
from constants import UTILITIES, SCHEDULE_40_ID


@dataclass
class Design:
    """
    A ready-to-run design.

    Attributes:
        name: design label, e.g. "design_1"
        feed: reactor inlet Stream of one train (fresh + recycled)
        steps: flowsheet steps for run_flowsheet
        n_trains: number of identical parallel trains
        params: every parameter used (defaults + overrides), for result tables
    """

    name: str
    feed: Stream
    steps: list
    n_trains: int
    params: dict


FEED_DEFAULTS = {
    "F_A": 20.0,
    "E_to_A": 2.4,
    "B_to_A": 1.0,
    "inert_fraction": 0.25,
    "T_in": 600.0,
    "P_in": 50e5,
    "catalyst": "b",
    "recycle_A": True,
    "recycle_E": True,
    "n_trains": 1,
}

DESIGN_1_DEFAULTS = {
    **FEED_DEFAULTS,
    "W": 60.0,  # total catalyst in the reactor (kg)
    "nps": 2,  # Schedule 40 nominal size (in)
    "n_tubes": 100,
    "coolant": "cooling_water",
}


def _merge(defaults, params):
    """
    Returns defaults overridden by params.

    Raises:
        ValueError if params contains a name that is not in defaults (catches typos)
    """
    unknowns = set(params) - set(defaults)

    if unknowns:
        raise ValueError(f"Parameters {sorted(unknowns)} are not recognized.")

    return {**defaults, **params}


def _jacket(coolant):
    """
    Jacket settings for a pbr step.

    Arguments:
        coolant: "cooling_water", "refrigerant", or None (adiabatic)

    Returns:
        {} if coolant is None, else {"U": U, "Ta": mean of the utility's temperature range}

    Raises:
        ValueError for any other coolant (steam and molten salts are heating utilities)
    """
    if coolant is None:
        return {}
    if coolant not in ("cooling_water", "refrigerant"):
        raise ValueError(
            f"Coolant {coolant} must be one of cooling_water or refrigerant."
        )
    U = UTILITIES[coolant]["U"]
    # approximation: Ta is the mean of coolant's T_min and T_max
    Ta = (UTILITIES[coolant]["T_min"] + UTILITIES[coolant]["T_max"]) / 2

    return {"U": U, "Ta": Ta}


def _feed(p):
    """Reactor inlet Stream from the feed parameters in p (uses make_feed)."""
    return make_feed(
        F_A=p["F_A"],
        E_to_A=p["E_to_A"],
        inert_fraction=p["inert_fraction"],
        T=p["T_in"],
        P=p["P_in"],
        B_to_A=p["B_to_A"],
    )


def _separation_steps(p):
    """
    Final separation train: sell F, D and G; recycle A and/or E if p["recycle_A"] / p["recycle_E"].

    Returns:
        list of ("separator", settings) steps
    """
    steps = []

    steps.append(("separator", {"species": "F"}))
    steps.append(("separator", {"species": "D"}))
    steps.append(("separator", {"species": "G"}))
    if p["recycle_A"]:
        steps.append(("separator", {"species": "A", "recycle": True}))
    if p["recycle_E"]:
        steps.append(("separator", {"species": "E", "recycle": True}))

    return steps


def design_1(params=None):
    """
    Design 1: one cooled multitubular PBR, then the separation train.

    Arguments:
        params: dict overriding any of DESIGN_1_DEFAULTS (None = all defaults);
                "W" is the TOTAL catalyst in the reactor, split equally between tubes

    Returns:
        Design

    Raises:
        ValueError for an unknown parameter name or coolant
    """
    p = _merge(DESIGN_1_DEFAULTS, params or {})

    W_tube = p["W"] / p["n_tubes"]
    catalyst = p["catalyst"]
    D = SCHEDULE_40_ID[p["nps"]]
    n_tubes = p["n_tubes"]

    pbr_settings = {
        "W": W_tube,
        "catalyst": catalyst,
        "D": D,
        "n_tubes": n_tubes,
        **_jacket(p["coolant"]),
    }
    steps = [("pbr", pbr_settings)] + _separation_steps(p)

    return Design("design_1", _feed(p), steps, p["n_trains"], p)

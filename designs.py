import math
from dataclasses import dataclass

import numpy as np
from stream import Stream, make_feed
from constants import (
    UTILITIES,
    SCHEDULE_40_ID,
    SPECIES,
    PBR_DIAMETERS,
    CATALYSTS,
    PBR_MAX_FEED,
)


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

DESIGN_2_DEFAULTS = {
    **FEED_DEFAULTS,
    "W1": 30.0,  # total catalyst, bed 1 (kg)
    "W2": 30.0,  # total catalyst, bed 2 (kg)
    "nps1": 2,
    "nps2": 2,
    "n_tubes1": 100,
    "n_tubes2": 100,
    "coolant1": "cooling_water",
    "coolant2": "cooling_water",  # None = adiabatic bed 2
    "T2_in": 600.0,  # bed 2 inlet T, set by the heat exchanger (K)
    "E_inject": 0.0,  # fresh E added before bed 2 (mol/s per train); 0 = none
    "membrane2": False,  # membrane on bed 2 (must stay ≤ 573 K)
    "separate_D": False,
}

DESIGN_3_DEFAULTS = {
    **FEED_DEFAULTS,
    "W_beds": (100.0, 100.0, 100.0),  # catalyst per bed (kg); one entry per bed
    "D": 0.9,  # vessel diameter (m), one of PBR_DIAMETERS
    "T_inter": 600.0,  # inlet T of beds 2, 3, ... (K)
    "separate_D": False,
}


FEED_TOTAL = PBR_MAX_FEED  # mol/s, default total reactor feed (the 250 mol/s cap)
TUBE_LENGTH = 3.0  # m, design basis for multitubular reactors


def tubes_for_length(W, nps, catalyst, L=TUBE_LENGTH):
    """
    Number of Schedule 40 tubes needed to hold W kg of catalyst in tubes about L m long.

    n = ceil(V / (A_tube · L)), with V = W / rho_b and A_tube = pi·D²/4.
    Rounded up, so the actual tubes are slightly shorter than L.
    """
    rho_b = CATALYSTS[catalyst]["rho_c"] * (1 - CATALYSTS[catalyst]["porosity"])
    V = W / rho_b
    A_tube = math.pi * SCHEDULE_40_ID[nps] ** 2 / 4
    return math.ceil(V / (A_tube * L))


def F_A_for_total(E_to_A, inert_fraction, B_to_A=1.0, total=FEED_TOTAL):
    """F_A (mol/s) that gives a total feed of `total` for the given ratios and inert fraction."""
    return total * (1 - inert_fraction) / (1 + B_to_A + E_to_A)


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


def _pbr_step(W_total, catalyst, nps, n_tubes, coolant, membrane=False):
    """("pbr", settings) for a multitubular bed: W_total kg split between n_tubes Schedule 40 tubes of size nps."""
    W_tube = W_total / n_tubes
    D = SCHEDULE_40_ID[nps]

    pbr_settings = {
        "W": W_tube,
        "catalyst": catalyst,
        "D": D,
        "n_tubes": n_tubes,
        **_jacket(coolant),
        "membrane": membrane,
    }

    return ("pbr", pbr_settings)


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

    steps = [
        _pbr_step(p["W"], p["catalyst"], p["nps"], p["n_tubes"], p["coolant"])
    ] + _separation_steps(p)

    return Design("design_1", _feed(p), steps, p["n_trains"], p)


def design_2(params=None):
    """
    Design 2: two cooled multitubular PBRs in series, a heat exchanger between them
    (utility chosen automatically), optional separation of D before bed 2,
    optional fresh E injected before bed 2, then the separation train.

    Arguments:
        params: dict overriding any of DESIGN_2_DEFAULTS (None = all defaults);
                "W1" and "W2" are TOTAL catalyst per reactor, split equally between tubes
        "separate_D": True to separate D (sold) between the beds, which lowers bed 2's feed

    Returns:
        Design

    Raises:
        ValueError for an unknown parameter name or coolant
    """
    p = _merge(DESIGN_2_DEFAULTS, params or {})

    hx_settings = {"T_out": p["T2_in"], "utility": "auto"}

    steps = [
        _pbr_step(p["W1"], p["catalyst"], p["nps1"], p["n_tubes1"], p["coolant1"]),
        ("hx", hx_settings),
    ]
    if p["separate_D"]:
        steps.append(("separator", {"species": "D"}))
    if p["E_inject"] > 0.0:
        flow = np.zeros(len(SPECIES))
        flow[SPECIES.index("E")] = p["E_inject"]
        added = Stream(flow, p["T2_in"], p["P_in"])
        steps.append(("mixer", {"added": added}))

    steps.append(
        _pbr_step(
            p["W2"],
            p["catalyst"],
            p["nps2"],
            p["n_tubes2"],
            p["coolant2"],
            p["membrane2"],
        )
    )
    steps += _separation_steps(p)

    return Design("design_2", _feed(p), steps, p["n_trains"], p)


def design_3(params=None):
    """
    Design 3: adiabatic PBRs in series (no jackets, one large vessel each), a heat exchanger
    after every bed except the last (utility chosen automatically), a separator for D after each heat exchanger
    if there's separation (p["separate_D"] is True), then the separation train.

    Arguments:
        params: dict overriding any of DESIGN_3_DEFAULTS (None = all defaults);
                the number of beds is len(W_beds)

    Returns:
        Design

    Raises:
        ValueError for an unknown parameter name, or if D is not one of PBR_DIAMETERS
    """
    p = _merge(DESIGN_3_DEFAULTS, params or {})

    if p["D"] not in PBR_DIAMETERS:
        raise ValueError(f"Bed diameter {p['D']} must be one of {PBR_DIAMETERS} m")

    steps = []

    for i, W in enumerate(p["W_beds"]):
        steps.append(("pbr", {"W": W, "catalyst": p["catalyst"], "D": p["D"]}))
        if i < len(p["W_beds"]) - 1:
            steps.append(("hx", {"T_out": p["T_inter"], "utility": "auto"}))
            if p["separate_D"]:
                steps.append(("separator", {"species": "D"}))

    steps += _separation_steps(p)

    return Design("design_3", _feed(p), steps, p["n_trains"], p)

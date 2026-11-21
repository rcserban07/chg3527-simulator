import numbers
from dataclasses import dataclass
from units import pbr, heat_exchanger, choose_utility, compressor, separator, mixer
from stream import Stream


def _run_pbr(stream, settings):
    """
    Runs pbr() on one tube of a multitubular reactor and scales the result to the whole reactor.

    settings may contain "n_tubes" (default 1): number of identical tubes in parallel.
    The inlet is split equally between tubes; the outlet is the sum of all tubes.
    The other settings are passed to pbr() unchanged ("D" is the inner diameter of one tube).

    info contains:
        - sol: the solver result (profiles) of ONE tube;
        - W_limit: W in kg where T reached 650 K in one tube, or None;
        - hit_limit: True if the bed stopped at the limit;
        - W_used: catalyst mass actually used in ONE tube (kg), i.e. W_limit if stopped, else the requested W;
        - n_tubes: number of tubes;
        - W_total: catalyst mass in the whole reactor (kg) = W_used × n_tubes.

    Raises:
        ValueError if n_tubes is not an integer ≥ 1
    """
    pbr_settings = dict(settings)
    n_tubes = pbr_settings.pop("n_tubes", 1)

    if (
        not isinstance(n_tubes, numbers.Integral)
        or isinstance(n_tubes, bool)
        or n_tubes < 1
    ):
        raise ValueError(
            f"n_tubes must be an integer of at least 1. Currently: {n_tubes}"
        )

    pbr_stream = Stream(stream.F / n_tubes, stream.T, stream.P)

    tube_out, sol, W_limit = pbr(pbr_stream, **pbr_settings)

    stream_out = Stream(tube_out.F * n_tubes, tube_out.T, tube_out.P)

    hit_limit = W_limit is not None

    W_used = W_limit if hit_limit else settings["W"]
    W_total = W_used * n_tubes

    info = {
        "sol": sol,
        "W_limit": W_limit,
        "hit_limit": hit_limit,
        "W_used": W_used,
        "n_tubes": n_tubes,
        "W_total": W_total,
    }

    return stream_out, info


def _run_hx(stream, settings):
    """Runs heat_exchanger(); info = {"Q": heat duty in W (> 0 if the stream is heated), "utility": the utility actually used (auto is accepted)}."""
    utility = settings.get("utility", "cooling_water")
    if utility == "auto":
        utility = choose_utility(stream.T, settings["T_out"])
    settings = {**settings, "utility": utility}
    stream_out, Q = heat_exchanger(stream, **settings)
    info = {"Q": Q, "utility": utility}

    return stream_out, info


def _run_compressor(stream, settings):
    """Runs compressor(); info is empty (no extra outputs)."""
    stream_out = compressor(stream, **settings)
    info = {}

    return stream_out, info


def _run_separator(stream, settings):
    """
    Runs separator(); the separated stream is either removed from the plant or recycled.

    settings may contain "recycle" (default False). If True, the separated stream is assumed
    pure and returned to the reactor inlet (loop not simulated); only "A" or "E" can be recycled.

    info = {"separated": the Stream removed by the separator, "recycle": True/False}

    Raises:
        ValueError if recycle is True for a species other than A or E
    """
    separator_settings = dict(settings)
    recycle = separator_settings.pop("recycle", False)

    if recycle and settings["species"] not in ("A", "E"):
        raise ValueError(
            f"Species {settings['species']} cannot be recycled. Only A and E can be recycled"
        )
    stream_out, separated = separator(stream, **separator_settings)
    info = {"separated": separated, "recycle": recycle}

    return stream_out, info


def _run_mixer(stream, settings):
    """Runs mixer(); info is empty (the added stream is in settings["added"])."""
    stream_out = mixer(stream, **settings)
    info = {}

    return stream_out, info


@dataclass
class FlowsheetResult:
    """
    Result of running a flowsheet (one train).

    Attributes:
        product: final Stream after the last step
        records: one dict per step, in order, with keys "name", "settings", "inlet", "outlet", "info"
        separated: Streams removed by separators, in order (for product sales)
        recycled: Streams separated with recycle=True, in order (returned to the inlet: not sold, not lost)
    """

    product: Stream
    records: list
    separated: list
    recycled: list


ADAPTERS = {
    "pbr": _run_pbr,
    "hx": _run_hx,
    "compressor": _run_compressor,
    "separator": _run_separator,
    "mixer": _run_mixer,
}


def run_flowsheet(feed, steps):
    """
    Runs a sequence of units, passing each outlet to the next step.

    Arguments:
        feed: inlet Stream of the flowsheet
        steps: list of (name, settings) pairs, e.g. ("pbr", {"W": 15, "catalyst": "b", "D": 0.9});
               name is a key of ADAPTERS, settings are passed to that unit as keyword arguments

    Returns:
        FlowsheetResult

    Raises:
        ValueError if a step name is not a known unit
    """

    stream = feed.copy()
    records = []
    separated = []
    recycled = []

    for name, settings in steps:
        if name not in ADAPTERS:
            raise ValueError(f"Unknown unit '{name}'. Must be one of {list(ADAPTERS)}")

        stream_out, info = ADAPTERS[name](stream, settings)

        step_record = {
            "name": name,
            "settings": settings,
            "inlet": stream,
            "outlet": stream_out,
            "info": info,
        }

        records.append(step_record)

        if "separated" in info:
            if info["recycle"]:
                recycled.append(info["separated"])
            else:
                separated.append(info["separated"])

        stream = stream_out

    return FlowsheetResult(stream, records, separated, recycled)


def last_bed(result):
    """
    Returns the record of the last packed bed in a flowsheet result.

    Arguments:
        result: FlowsheetResult

    Returns:
        the step record (dict) of the last "pbr" step

    Raises:
        ValueError if the design has no packed bed
    """
    last = None

    for record in result.records:
        if record["name"] == "pbr":
            last = record
    if last is None:
        raise ValueError("Design has no packed bed: C fraction is undefined")

    return last

import pytest
import numpy as np
from designs import (
    _merge,
    _jacket,
    _separation_steps,
    design_1,
    design_2,
    design_3,
    FEED_DEFAULTS,
    DESIGN_1_DEFAULTS,
)
from flowsheet import run_flowsheet
from constants import SCHEDULE_40_ID, SPECIES


def test_merge_overrides_defaults():
    """Values in params replace defaults; other defaults are kept."""
    defaults = {"W": 60.0, "n_tubes": 100, "nps": 2}
    params = {"n_tubes": 150}
    merged = _merge(defaults, params)
    assert merged["n_tubes"] == params["n_tubes"]
    assert merged["W"] == defaults["W"]
    assert merged["nps"] == defaults["nps"]


def test_merge_rejects_unknown_parameter():
    """A misspelled name (e.g. "n_tube") raises ValueError naming it."""
    defaults = {"W": 60.0, "n_tubes": 100, "nps": 2}
    params = {"n_tube": 150}
    with pytest.raises(ValueError, match="n_tube"):
        _merge(defaults, params)


def test_jacket_cooling_water():
    """cooling_water gives U = 750 and Ta = mean of 298.15 and 303.15 K."""
    assert _jacket("cooling_water")["U"] == 750
    assert _jacket("cooling_water")["Ta"] == pytest.approx(300.65)


def test_jacket_none_is_adiabatic():
    """coolant None gives {} (no U, no Ta)."""
    assert _jacket(None) == {}


def test_jacket_rejects_heating_utility():
    """coolant "steam" raises ValueError."""
    with pytest.raises(ValueError, match="cooling_water or refrigerant"):
        _jacket("steam")


def test_separation_steps_sell_products_and_recycle():
    """With both recycles on: separators for F, D, G (no recycle) and A, E (recycle=True)."""
    p = {**FEED_DEFAULTS, "recycle_A": True, "recycle_E": True}
    steps = _separation_steps(p)
    expected = [
        ("separator", {"species": "F"}),
        ("separator", {"species": "D"}),
        ("separator", {"species": "G"}),
        ("separator", {"species": "A", "recycle": True}),
        ("separator", {"species": "E", "recycle": True}),
    ]
    assert steps == expected


def test_separation_steps_without_recycle():
    """With both recycles off: only F, D and G separators."""
    p = {**FEED_DEFAULTS, "recycle_A": False, "recycle_E": False}
    steps = _separation_steps(p)
    expected = [
        ("separator", {"species": "F"}),
        ("separator", {"species": "D"}),
        ("separator", {"species": "G"}),
    ]
    assert steps == expected


def test_design_1_defaults_run():
    """design_1() runs through run_flowsheet without error."""
    d = design_1()
    result = run_flowsheet(d.feed, d.steps)
    assert len(result.records) == len(d.steps)  # every step ran


def test_design_1_splits_W_between_tubes():
    """W=60, n_tubes=100 gives W=0.6 kg per tube in the pbr settings, and W_total = 60 after the run."""
    d = design_1()
    assert d.steps[0][1]["W"] == pytest.approx(0.6)
    run = run_flowsheet(d.feed, d.steps)
    for record in run.records:
        if record["name"] == "pbr":
            W_total = record["info"]["W_total"]
    assert W_total == pytest.approx(60.0)


def test_design_1_uses_schedule_40_diameter():
    """nps=2 gives D = SCHEDULE_40_ID[2]."""
    d = design_1()
    assert d.steps[0][1]["D"] == pytest.approx(SCHEDULE_40_ID[2])


def test_design_1_params_recorded():
    """design.params contains the overrides and every default."""
    d = design_1({"n_tubes": 150})
    assert d.params == {**DESIGN_1_DEFAULTS, "n_tubes": 150}


def test_design_2_defaults_run():
    """design_2() runs through run_flowsheet; every step ran."""
    d = design_2()
    result = run_flowsheet(d.feed, d.steps)
    assert len(result.records) == len(d.steps)


def test_design_2_no_mixer_without_injection():
    """E_inject = 0 gives no mixer step."""
    d = design_2()
    assert "mixer" not in [name for name, _ in d.steps]


def test_design_2_injects_E():
    """E_inject = 10 gives one mixer step adding 10 mol/s of E and nothing else."""
    d = design_2({"E_inject": 10.0})
    mixers = [settings for name, settings in d.steps if name == "mixer"]
    assert len(mixers) == 1

    expected = np.zeros(len(SPECIES))
    expected[SPECIES.index("E")] = 10.0
    assert mixers[0]["added"].F == pytest.approx(expected)


def test_design_2_bed2_starts_at_T2_in():
    """After the run, bed 2's inlet T equals T2_in (with and without E injection)."""
    for E in (0.0, 10.0):
        d = design_2({"E_inject": E})
        result = run_flowsheet(d.feed, d.steps)
        beds = [r for r in result.records if r["name"] == "pbr"]
        assert beds[1]["inlet"].T == pytest.approx(d.params["T2_in"])


def test_design_2_membrane_on_bed2_only():
    """membrane2 = True puts membrane=True on bed 2 and not on bed 1."""
    d = design_2({"membrane2": True})
    beds = [settings for name, settings in d.steps if name == "pbr"]
    assert not beds[0]["membrane"]
    assert beds[1]["membrane"]


def test_design_3_beds_and_coolers():
    """Three beds give pbr, hx, pbr, hx, pbr, then the separators (no hx after the last bed)."""
    d = design_3()
    names = [name for name, _ in d.steps if name != "separator"]
    assert names == ["pbr", "hx", "pbr", "hx", "pbr"]


def test_design_3_beds_adiabatic():
    """No pbr step in design 3 has a U setting."""
    d = design_3()
    for name, setting in d.steps:
        if name == "pbr":
            assert "U" not in setting


def test_design_3_rejects_non_catalogue_diameter():
    """D = 0.5 raises ValueError."""
    with pytest.raises(ValueError, match="Bed diameter 0.5"):
        design_3({"D": 0.5})


def test_design_3_defaults_run():
    """design_3() runs through run_flowsheet; every step ran."""
    d = design_3()
    result = run_flowsheet(d.feed, d.steps)
    assert len(result.records) == len(d.steps)


def test_design_2_no_interstage_separator_by_default():
    """With separate_D False, the steps before the final separation train are pbr, hx, pbr."""
    d = design_2()
    assert d.steps[0][0] == "pbr"
    assert d.steps[1][0] == "hx"


def test_design_2_separates_D_between_beds():
    """separate_D True gives pbr, hx, separator(D), pbr, then the final separation train."""
    d = design_2({"separate_D": True})
    assert d.steps[0][0] == "pbr"
    assert d.steps[1][0] == "hx"
    assert d.steps[2] == ("separator", {"species": "D"})
    assert d.steps[3][0] == "pbr"


def test_design_3_separates_D_after_each_cooler():
    """With 3 beds and separate_D True: pbr, hx, sep(D), pbr, hx, sep(D), pbr, then the final train."""
    d = design_3({"separate_D": True})
    end = d.steps.index(("separator", {"species": "F"}))
    names = [name for name, _ in d.steps[:end]]
    assert names == ["pbr", "hx", "separator", "pbr", "hx", "separator", "pbr"]
    assert d.steps[2] == ("separator", {"species": "D"})


def test_design_2_separation_lowers_bed2_feed():
    """After the run, bed 2's inlet total flow (F_T) is lower with separate_D than without."""
    flows = []
    for sep in (False, True):
        d = design_2({"separate_D": sep})
        result = run_flowsheet(d.feed, d.steps)
        beds = [r for r in result.records if r["name"] == "pbr"]
        flows.append(beds[1]["inlet"].F_T)
    assert flows[1] < flows[0]
    assert d.steps[2] == ("separator", {"species": "D"})

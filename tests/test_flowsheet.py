import pytest
import numpy as np
from units import pbr, heat_exchanger, compressor, separator, mixer, iE
from flowsheet import (
    _run_pbr,
    _run_hx,
    _run_compressor,
    _run_separator,
    _run_mixer,
    run_flowsheet,
    last_bed,
    ADAPTERS,
)
from stream import Stream


def test_run_pbr_flags_limit_hit(feed, pbr_settings):
    _, info = _run_pbr(feed, pbr_settings)
    assert info["hit_limit"]
    assert info["W_used"] == pytest.approx(18.085, rel=1e-3)


def test_run_pbr_no_limit_uses_requested_W(feed, pbr_settings):
    short = {**pbr_settings, "W": 10}
    _, info = _run_pbr(feed, short)
    assert not info["hit_limit"]
    assert info["W_used"] == pytest.approx(10)


def test_run_pbr_matches_direct_pbr(feed, pbr_settings):
    stream_pbr, _, _ = pbr(feed, **pbr_settings)
    stream_run_fs, _ = _run_pbr(feed, pbr_settings)
    assert stream_pbr.F == pytest.approx(stream_run_fs.F)
    assert stream_pbr.T == stream_run_fs.T and stream_pbr.P == stream_run_fs.P


def test_run_hx_matches_direct_hx(feed, hx_settings):
    stream_hx, Q_direct = heat_exchanger(feed, **hx_settings)
    stream_run_fs, info = _run_hx(feed, hx_settings)
    assert stream_hx.F == pytest.approx(stream_run_fs.F)
    assert stream_hx.T == stream_run_fs.T and stream_hx.P == stream_run_fs.P
    assert info["Q"] == pytest.approx(Q_direct)


def test_run_compressor_matches_direct_compressor(feed, compressor_settings):
    new_feed = Stream(feed.F, feed.T, 47e5)
    stream_compressor = compressor(new_feed, **compressor_settings)
    stream_run_fs, _ = _run_compressor(new_feed, compressor_settings)
    assert stream_compressor.F == pytest.approx(stream_run_fs.F)
    assert (
        stream_compressor.T == stream_run_fs.T
        and stream_compressor.P == stream_run_fs.P
    )


def test_run_separator_matches_direct_separator(feed, separator_settings):
    stream_separator, separated_direct = separator(feed, **separator_settings)
    stream_run_fs, info = _run_separator(feed, separator_settings)
    assert stream_separator.F == pytest.approx(stream_run_fs.F)
    assert (
        stream_separator.T == stream_run_fs.T and stream_separator.P == stream_run_fs.P
    )
    assert info["separated"].F == pytest.approx(separated_direct.F)


def test_run_mixer_matches_direct_mixer(feed, mixer_settings):
    stream_mixer = mixer(feed, **mixer_settings)
    stream_run_fs, _ = _run_mixer(feed, mixer_settings)
    assert stream_mixer.F == pytest.approx(stream_run_fs.F)
    assert stream_mixer.T == stream_run_fs.T and stream_mixer.P == stream_run_fs.P


def test_run_flowsheet_single_pbr_matches_adapter(feed, pbr_settings):
    steps = [("pbr", pbr_settings)]
    out = run_flowsheet(feed, steps)
    stream_out_direct, _ = ADAPTERS["pbr"](feed, pbr_settings)
    assert out.product.F == pytest.approx(stream_out_direct.F)
    assert out.product.T == stream_out_direct.T and out.product.P == stream_out_direct.P


def test_run_flowsheet_chains_outlet_to_next_inlet(feed, pbr_settings, hx_settings):
    steps = [("pbr", pbr_settings), ("hx", hx_settings)]
    out = run_flowsheet(feed, steps)
    pbr_record = out.records[0]
    hx_record = out.records[1]
    assert pbr_record["outlet"].F == pytest.approx(hx_record["inlet"].F)
    assert (
        pbr_record["outlet"].T == hx_record["inlet"].T
        and pbr_record["outlet"].P == hx_record["inlet"].P
    )


def test_run_flowsheet_records_every_step(feed, pbr_settings, hx_settings):
    steps = [("pbr", pbr_settings), ("hx", hx_settings)]
    out = run_flowsheet(feed, steps)
    assert len(out.records) == len(steps)
    for i in range(len(steps)):
        assert steps[i][0] == out.records[i]["name"]


def test_run_flowsheet_collects_separated_streams(feed, separator_settings):
    steps = [("separator", separator_settings)]
    out = run_flowsheet(feed, steps)
    assert len(out.separated) == 1


def test_run_flowsheet_rejects_unknown_unit(feed, pbr_settings):
    steps = [("PBR", pbr_settings)]
    with pytest.raises(ValueError, match="Unknown unit"):
        run_flowsheet(feed, steps)


def test_run_flowsheet_empty_steps_returns_feed(feed):
    steps = []
    out = run_flowsheet(feed, steps)
    assert out.product.F == pytest.approx(feed.F)
    assert out.product.T == feed.T and out.product.P == feed.P


def test_run_pbr_one_tube_matches_default(feed, pbr_settings):
    """n_tubes=1 gives the same outlet as leaving n_tubes out."""
    tube_out, _ = _run_pbr(feed, {**pbr_settings, "n_tubes": 1})
    default_out, _ = _run_pbr(feed, pbr_settings)
    assert tube_out.F == pytest.approx(default_out.F)
    assert tube_out.T == default_out.T and tube_out.P == default_out.P


def test_run_pbr_n_tubes_scales_outlet_flows(feed, pbr_settings):
    """4 tubes fed 4× the flow give 4× the outlet flows of one tube, with the same T and P."""
    big_feed = Stream(feed.F * 4, feed.T, feed.P)
    tube_out, _ = _run_pbr(big_feed, {**pbr_settings, "n_tubes": 4})
    default_out, _ = _run_pbr(feed, pbr_settings)
    assert tube_out.F == pytest.approx(default_out.F * 4)
    assert tube_out.T == pytest.approx(default_out.T)
    assert tube_out.P == pytest.approx(default_out.P)


def test_run_pbr_n_tubes_info(feed, pbr_settings):
    """info reports n_tubes, and W_total = W_used × n_tubes."""
    _, info = _run_pbr(feed, {**pbr_settings, "n_tubes": 4})
    assert info["n_tubes"] == 4
    assert info["W_total"] == info["W_used"] * info["n_tubes"]


def test_run_pbr_does_not_modify_settings(feed, pbr_settings):
    """The settings dict still contains n_tubes after the run (it is copied, not modified)."""
    settings = {**pbr_settings, "n_tubes": 4}
    _run_pbr(feed, settings)
    assert settings["n_tubes"] == 4


def test_run_pbr_rejects_invalid_n_tubes(feed, pbr_settings):
    """n_tubes = 0 or 2.5 raises ValueError mentioning n_tubes."""
    with pytest.raises(ValueError, match="n_tubes"):
        _run_pbr(feed, {**pbr_settings, "n_tubes": 2.5})
    with pytest.raises(ValueError, match="n_tubes"):
        _run_pbr(feed, {**pbr_settings, "n_tubes": 0})


def test_run_pbr_accepts_numpy_integer_n_tubes(feed, pbr_settings):
    """n_tubes given as a NumPy integer (e.g. from np.arange) is accepted."""
    _, info = _run_pbr(feed, {**pbr_settings, "n_tubes": np.int64(4)})
    assert info["n_tubes"] == 4


def test_run_separator_recycle_flag_in_info(feed, separator_settings):
    """info["recycle"] is True when recycle=True is set, and False by default."""
    _, info = _run_separator(feed, separator_settings)
    assert not info["recycle"]
    separator_settings = {**separator_settings, "recycle": True}
    _, info = _run_separator(feed, separator_settings)
    assert info["recycle"]


def test_run_separator_does_not_modify_settings(feed, separator_settings):
    """The settings dict still contains recycle after the run (it is copied, not modified)."""
    settings = {**separator_settings, "recycle": True}
    _run_separator(feed, settings)
    assert settings["recycle"]


def test_run_separator_rejects_recycle_of_other_species(feed):
    """recycle=True for a species other than A or E (e.g. F) raises ValueError mentioning recycle."""
    settings = {"species": "F", "recovery": 0.99, "recycle": True}
    with pytest.raises(ValueError, match="cannot be recycled"):
        _run_separator(feed, settings)


def test_run_flowsheet_recycled_streams_kept_apart(
    feed, pbr_settings, separator_settings
):
    """A recycled stream goes to result.recycled, not to result.separated."""
    steps = [
        ("pbr", pbr_settings),
        ("separator", {**separator_settings, "recycle": True}),
    ]
    run = run_flowsheet(feed, steps)
    for stream in run.recycled:
        assert stream.F[iE]
    for stream in run.separated:
        assert not stream.F[iE]


def test_last_bed_returns_last_pbr_record(feed, pbr_settings, hx_settings):
    """With pbr → hx → pbr, last_bed returns the third record."""
    steps = [("pbr", pbr_settings), ("hx", hx_settings), ("pbr", pbr_settings)]
    run = run_flowsheet(feed, steps)
    record = last_bed(run)
    assert run.records[-1] is record


def test_last_bed_rejects_design_without_bed(feed, hx_settings):
    """A design with no pbr raises ValueError mentioning 'no packed bed'."""
    steps = [("hx", hx_settings)]
    run = run_flowsheet(feed, steps)
    with pytest.raises(ValueError, match="Design has no packed bed"):
        last_bed(run)


def test_run_hx_auto_records_utility_used(feed):
    """With utility="auto", info["utility"] is the chosen utility and the record keeps "auto"."""
    hx_settings = {"T_out": 550.0, "utility": "auto"}
    _, info = _run_hx(feed, hx_settings)
    assert info["utility"] == "cooling_water"
    assert hx_settings["utility"] == "auto"

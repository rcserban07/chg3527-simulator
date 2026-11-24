import pytest
import pandas as pd
import matplotlib.pyplot as plt
from units import pbr, iF
from results import (
    sol_to_dataframe,
    export_tables,
    plot_sweep,
    system_profile,
    stream_table,
    export_design,
    design_tables,
    F_COLUMNS,
)
from sweep import sweep, grid
from designs import design_1, design_2
from constraints import check_constraints
from flowsheet import run_flowsheet
from stream import Stream
from constants import SPECIES


def test_sol_to_dataframe_shape_and_columns(feed):
    _, sol, _ = pbr(feed, 10, "b", 0.9)
    df = sol_to_dataframe(sol)
    assert len(df) == len(sol.t)
    assert list(df.columns) == [
        "W_kg",
        "F_A",
        "F_B",
        "F_C",
        "F_D",
        "F_E",
        "F_F",
        "F_G",
        "F_I",
        "T_K",
        "P_Pa",
        "P_bar",
    ]


def test_sol_to_dataframe_values_match_sol(feed):
    _, sol, _ = pbr(feed, 10, "b", 0.9)
    df = sol_to_dataframe(sol)
    assert df["F_F"].to_numpy() == pytest.approx(sol.y[iF])
    assert df["P_Pa"].to_numpy() == pytest.approx(sol.y[9])
    assert df["P_bar"].to_numpy() == pytest.approx(sol.y[9] / 1e5)


def test_export_tables_creates_sheets(tmp_path):
    tables = {"one": pd.DataFrame({"a": [1, 2]}), "two": pd.DataFrame({"b": [3, 4]})}
    path = tmp_path / "tests.xlsx"
    export_tables(tables, path)
    assert pd.ExcelFile(path).sheet_names == ["one", "two"]


def test_plot_sweep_saves_file(tmp_path):
    """plot_sweep writes a PNG at the given path."""
    df = sweep(design_1, grid(nps=[2, 6], coolant=["cooling_water", "refrigerant"]))
    path = tmp_path / "plot.png"
    fig = plot_sweep(df, "nps", path, x_label="Tube size (NPS, in)")
    assert path.is_file()
    plt.close(fig)


def test_plot_sweep_has_six_panels(tmp_path):
    """The figure has 6 axes."""
    df = sweep(design_1, grid(nps=[2, 6], coolant=["cooling_water", "refrigerant"]))
    path = tmp_path / "plot.png"
    fig = plot_sweep(df, "nps", path, x_label="Tube size (NPS, in)")
    assert len(fig.axes) == 6
    plt.close(fig)


def test_plot_sweep_skips_failed_runs(tmp_path):
    """A sweep containing a failed run (pressure collapse) still plots without error."""
    df = sweep(design_1, [{"nps": 6}, {"nps": 1, "n_tubes": 1}])
    assert df["error"].notna().any()  # make sure one run really failed
    fig = plot_sweep(df, "nps", tmp_path / "plot.png")
    assert (tmp_path / "plot.png").is_file()
    plt.close(fig)


def test_plot_sweep_one_line_per_group(tmp_path):
    """With group="coolant" and two coolants, the first panel has two lines."""
    df = sweep(design_1, grid(nps=[2, 6], coolant=["cooling_water", "refrigerant"]))
    fig = plot_sweep(df, "nps", tmp_path / "plot.png", group="coolant")

    ax = fig.axes[0]
    labelled = [l for l in ax.get_lines() if not l.get_label().startswith("_")]
    assert len(labelled) == 2
    plt.close(fig)


def test_system_profile_one_bed_matches_sol(flowsheet_test_run):
    """For one bed with one tube, W_cum_kg equals sol.t and the flows equal sol.y."""
    prof = system_profile(flowsheet_test_run)
    sol = flowsheet_test_run.records[0]["info"]["sol"]
    assert prof["W_cum_kg"].to_numpy() == pytest.approx(sol.t)
    assert prof[F_COLUMNS].to_numpy() == pytest.approx(sol.y[:8].T)


def test_system_profile_scales_with_tubes(feed, pbr_settings):
    """4 tubes fed 4x the feed give 4x the flows and 4x W_cum_kg, with the same T."""
    big_feed = Stream(feed.F * 4, feed.T, feed.P)
    run_1_tube = run_flowsheet(feed, [("pbr", pbr_settings)])
    run_4_tubes = run_flowsheet(big_feed, [("pbr", {**pbr_settings, "n_tubes": 4})])
    prof_1 = system_profile(run_1_tube)
    prof_4 = system_profile(run_4_tubes)
    assert prof_4["W_cum_kg"].to_numpy() == pytest.approx(
        4 * prof_1["W_cum_kg"].to_numpy()
    )
    assert prof_4[F_COLUMNS].to_numpy() == pytest.approx(
        4 * prof_1[F_COLUMNS].to_numpy()
    )
    assert prof_4["T_K"].to_numpy() == pytest.approx(prof_1["T_K"].to_numpy())


def test_system_profile_cumulative_W_across_beds(feed, pbr_settings):
    """With pbr → hx → pbr, bed 2 starts at bed 1's W_total."""
    steps = [
        ("pbr", pbr_settings),
        ("hx", {"T_out": 600.0, "utility": "cooling_water"}),
        ("pbr", pbr_settings),
    ]
    result = run_flowsheet(feed, steps)
    prof = system_profile(result)

    bed2 = prof[prof["bed"] == 2]
    assert bed2["W_cum_kg"].iloc[0] == pytest.approx(
        result.records[0]["info"]["W_total"]
    )


SHEETS = ["parameters", "constraints", "performance", "economics", "streams", "profile"]


@pytest.fixture(scope="module")
def d2_sep_run():
    """Design 2 with interstage D separation and its run: beds, a heat exchanger, and separators (sold and recycled)."""
    d = design_2({"separate_D": True})
    return d, run_flowsheet(d.feed, d.steps)


def test_stream_table_one_row_per_step(d2_sep_run):
    """design_2 with separate_D: one row per flowsheet step, in order."""
    d, result = d2_sep_run
    table = stream_table(result)
    assert len(table) == len(d.steps)
    assert list(table["step"]) == list(range(1, len(d.steps) + 1))
    assert list(table["unit"]) == [name for name, _ in d.steps]
    assert table.loc[0, F_COLUMNS].to_numpy(dtype=float) == pytest.approx(
        result.records[0]["outlet"].F
    )


def test_stream_table_records_removed_streams(d2_sep_run):
    """The interstage separator row shows D removed and sold; the recycle rows show recycled; a bed row shows None."""
    _, result = d2_sep_run
    table = stream_table(result)

    interstage = table.iloc[2]  # steps: pbr, hx, separator (D), pbr, ...
    assert interstage["unit"] == "separator"
    assert interstage["removed_species"] == "D"
    assert interstage["removed_to"] == "sold"
    assert interstage["removed_flow"] == pytest.approx(
        result.records[2]["info"]["separated"].F_T
    )

    recycled = table[table["removed_to"] == "recycled"]
    assert set(recycled["removed_species"]) == {"A", "E"}

    assert pd.isna(table.iloc[0]["removed_species"])  # first bed: nothing removed


def test_export_design_sheets(d2_sep_run, tmp_path):
    """The workbook has exactly the six documented sheets."""
    d, result = d2_sep_run
    path = tmp_path / "design.xlsx"
    export_design(d, result, path)
    workbook = pd.read_excel(path, sheet_name=None)
    assert list(workbook) == SHEETS


def test_export_design_constraints_match(d2_sep_run, tmp_path):
    """The constraints sheet has one row per constraint, with the same ok values as check_constraints."""
    d, result = d2_sep_run
    path = tmp_path / "design.xlsx"
    export_design(d, result, path)
    sheet = pd.read_excel(path, sheet_name="constraints")
    checks = check_constraints(result, d.feed, d.n_trains)
    assert list(sheet["constraint"]) == list(checks)
    assert list(sheet["ok"]) == [c["ok"] for c in checks.values()]


def test_export_design_parameters_include_overrides(tmp_path):
    """A parameter passed to the design (e.g. W2 = 3000) appears with that value in the parameters sheet."""
    d = design_2({"separate_D": True, "W2": 3000.0})
    result = run_flowsheet(d.feed, d.steps)
    path = tmp_path / "design.xlsx"
    export_design(d, result, path)
    sheet = pd.read_excel(path, sheet_name="parameters")
    assert sheet.loc[sheet["name"] == "W2", "value"].iloc[0] == pytest.approx(3000.0)


def test_design_tables_match_workbook_sheets(d2_sep_run):
    """design_tables returns the six tables, in the order of the workbook sheets."""
    d, result = d2_sep_run
    assert list(design_tables(d, result)) == SHEETS


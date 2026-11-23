import pytest
import pandas as pd
import matplotlib.pyplot as plt
from units import pbr, iF
from results import sol_to_dataframe, export_tables, plot_sweep
from sweep import sweep, grid
from designs import design_1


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

import pytest
import pandas as pd
from units import pbr, iF
from results import sol_to_dataframe, export_tables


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

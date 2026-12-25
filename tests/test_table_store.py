from pathlib import Path

import pandas as pd
import pytest

from src.table_store import TableStore
from src.tools.dataset import PreparedDataset
from src.tools.preprocessing import convert_frame_column, filter_frame


def test_saved_tables_and_replay(tmp_path, monkeypatch):
    store = TableStore(tmp_path / "t")
    original = store.save_original("events.csv", b"day,region\n2025-01-01, East \n2025-01-02,West\n")
    frame = store.read(original)
    params = {"column_name": "region", "operator": "equals", "value": "east"}
    clean = filter_frame(frame, **params)
    conversion = {"column_name": "day", "data_type": "date", "date_format": None}
    clean = convert_frame_column(clean, **conversion)
    steps = (
        {"tool": "filter_rows", "parameters": params, "rows_before": 2, "rows_after": 1, "detail": "Filtered."},
        {"tool": "convert_column", "parameters": conversion, "rows_before": 1, "rows_after": 1, "detail": "Converted."},
    )
    saved = store.save_prepared(original, PreparedDataset(clean, steps))
    reopened = TableStore(tmp_path / "t")
    catalog = reopened.list()
    assert set(catalog) == {original.key, saved.key}
    pd.testing.assert_frame_equal(reopened.read(saved), clean)
    assert len(reopened.read(original)) == 2
    assert reopened.save_prepared(original, PreparedDataset(clean, steps)).key == saved.key

    script, implementation = reopened.preparation_code(saved)
    assert "str.casefold" in implementation and "pd.to_datetime" in implementation
    monkeypatch.chdir(tmp_path)
    exec(compile(script, "replay.py", "exec"), {})
    output = Path(f"cleaned-{saved.key[:10]}.csv")
    assert pd.read_csv(output)["region"].tolist() == ["East"]  # Stray spaces are removed when the table is read.


def test_delete_checks_the_confirmed_versions_and_rolls_back_a_failed_move(tmp_path, monkeypatch):
    store = TableStore(tmp_path / "t")
    original = store.save_original("data.csv", b"region\nEast\nWest\n")
    params = {"column_name": "region", "operator": "equals", "value": "East"}
    steps = ({"tool": "filter_rows", "parameters": params, "rows_before": 2, "rows_after": 1, "detail": "Filtered."},)
    frame = filter_frame(store.read(original), **params)
    version = store.save_prepared(original, PreparedDataset(frame, steps))

    with pytest.raises(ValueError, match="versions changed"):
        store.delete(original.key)
    assert set(store.list()) == {original.key, version.key}

    rename = Path.rename

    def locked_version(path, target):
        if path == store.path(version.key):
            raise PermissionError("The version is in use.")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", locked_version)
    with pytest.raises(PermissionError):
        store.delete(original.key, versions=(version.key,))
    assert set(store.list()) == {original.key, version.key}
    assert not list(store.directory.glob("*.del"))

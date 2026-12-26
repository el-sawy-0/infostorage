"""Tests for the state shared by the Gradio tabs."""

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from modules.session import DEFAULTS, Session


@pytest.mark.parametrize("level,usable,minimum,penalty", [
    ("RAID 0", 800, 2, 1),
    ("RAID 1", 400, 2, 2),
    ("RAID 5", 600, 3, 4),
    ("RAID 6", 400, 4, 6),
    ("RAID 10", 400, 4, 2),
])
def test_calculator_applies_valid_configuration(level, usable, minimum, penalty):
    state = Session()
    result = state.apply(4, 200, level, *DEFAULTS[3:])
    assert state.cfg["raid_level"] == level
    assert result["usable"] == usable
    assert result["redundancy"] == 800 - usable
    assert result["efficiency"] == usable / 8
    assert result["minimum"] == minimum
    assert result["penalty"] == penalty
    assert result["recommended"] == max(result["capacity_disks"], result["performance_disks"])


def test_configuration_validation_is_atomic():
    state = Session()
    saved = state.cfg.copy()
    for index, invalid in [(0, 2), (0, 4.5), (1, None), (3, 0), (5, float("nan")),
                           (6, -1), (7, 101), (8, 0), (9, -1)]:
        values = list(DEFAULTS)
        values[index] = invalid
        with pytest.raises(ValueError):
            state.apply(*values)
        assert state.cfg == saved


def test_folder_counts_chunks_and_previews_first_file(tmp_path):
    state = Session()
    csv, txt = tmp_path / "a.CSV", tmp_path / "b.txt"
    csv.write_text("id,name\n" + "".join(f"{i},item\n" for i in range(50_001)))
    txt.write_bytes(b"id\tname\n1\tCaf\xe9\n")
    assert state.load([txt]).loc[0, "name"] == "Café"
    preview = state.load([txt, tmp_path / "ignore.bin", csv], folder=True)
    assert state.dataset.paths == [str(csv), str(txt)]
    assert state.dataset.rows == 50_002
    assert state.dataset.size == csv.stat().st_size + txt.stat().st_size
    assert preview["id"].tolist() == list(range(100))
    for name, content in [("other.bin", b"x"), ("empty.csv", b""), ("header.csv", b"id,name\n")]:
        path = tmp_path / name
        path.write_bytes(content)
        with pytest.raises(ValueError):
            state.load([path])
        assert state.dataset.rows == 50_002


def test_simulation_sources_and_scaling(tmp_path):
    state = Session(report_root=tmp_path)
    with pytest.raises(ValueError, match="dataset"):
        list(state.simulate("Block-Level", ["RAID 5"], 10))
    with pytest.raises(ValueError, match="Upload"):
        list(state.simulate("File-Level", ["RAID 5"], 1, source="Files"))
    assert state.history.empty and state.performance is None
    csv = tmp_path / "sample.csv"
    csv.write_text("id,value\n1,a\n2,b\n")
    state.load([csv])
    list(state.simulate("Block-Level", ["RAID 5"], 2))
    assert state.points()[0]["dataset_size"] == 2
    assert state.cfg["chunk_rows"] == 2
    first = Path(state.performance)
    raw = tmp_path / "file.bin"
    raw.write_bytes(bytes(range(256)))
    list(state.simulate("File-Level", ["RAID 0"], 1, source="Files", files=[str(raw)]))
    list(state.simulate("File-Level", ["RAID 1"], 1, source="Folder", folder=[str(csv), str(raw)]))
    assert state.history["RAID Type"].tolist() == ["RAID 5", "RAID 0", "RAID 1"]
    assert state.cfg["strip_size_kb"] == 1
    assert Path(state.performance) != first and first.is_file()
    size = csv.stat().st_size
    assert [p["dataset_size"] * 1024**2 for p in state.points()] == [size, 256, size + 256]
    assert state.dataset.paths == [str(csv)]


def test_recovery_time_belongs_to_raid5(tmp_path):
    state = Session(report_root=tmp_path)
    csv = tmp_path / "sample.csv"
    csv.write_text("id,value\n1,a\n2,b\n")
    state.load([csv])
    list(state.simulate("Block-Level", ["RAID 5", "RAID 6"], 1))
    try:
        with pytest.raises(ValueError):
            state.recover()
        state.failure(1)
        assert "verified" in state.recover(2)
        assert state.parity is not None
        assert "verified" in state.recover()
        assert state.parity is None
        assert state.history.loc[0, "Rebuild Time"] > 0
        assert pd.isna(state.history.loc[1, "Rebuild Time"])
    finally:
        state.close()


def test_browser_sessions_lock_and_reset_independently(tmp_path):
    template = Session(report_root=tmp_path)
    a, b = deepcopy(template), deepcopy(template)
    csv = tmp_path / "sample.csv"
    csv.write_text("id,value\n1,a\n")
    try:
        with a.operation(), b.operation():
            with pytest.raises(ValueError, match="running"):
                with a.operation():
                    pytest.fail("The same session accepted overlapping operations.")
        for state in (a, b):
            with state.operation():
                state.load([csv])
                list(state.simulate("Block-Level", ["RAID 0"], 1))
                state.failure(1)
        assert a.performance != b.performance
        first, second = Path(a.parity["temp_dir"]), Path(b.parity["temp_dir"])
        a.reset()
        assert a.history.empty and not a.points() and a.performance is None
        assert a.dataset.rows == 1 and not first.exists()
        assert len(b.history) == 1 and second.exists()
        assert not template.logs and not template.dataset.paths
    finally:
        a.close()
        b.close()
    assert not second.exists()

"""Integration checks for the web interface without opening a browser."""

import json
from pathlib import Path
from zipfile import ZipFile

import gradio as gr
import pytest

from modules import gradio_app as ui
from modules.session import DEFAULTS, LEVELS, Session


def test_tab_order_and_events():
    app = ui.build_app()
    cfg = app.get_config_file()
    tabs = [c["props"]["label"] for c in cfg["components"] if c["type"] == "tabitem"]
    assert tabs == list(ui.TABS)
    assert {"calculate", "load_data", "load_folder", "run_blocks", "run_files",
            "graphs", "export_report", "save_log", "reset_session", "fail_disk",
            "rebuild", "reconstruct"} <= {event["api_name"] for event in cfg["dependencies"]}


def test_callback_validation_and_busy_session(tmp_path):
    session = Session(report_root=tmp_path)
    with pytest.raises(gr.Error, match="at least 3 disks"):
        ui.calculate(session, 2, *DEFAULTS[1:])
    assert "Load a dataset" in list(ui.run_blocks(session, LEVELS, 3))[-1][1]
    with session.operation(), pytest.raises(gr.Error, match="running"):
        ui.load_sample(session)
    assert not session.dataset.paths and session.history.empty


def test_gradio_workflow_and_downloads(tmp_path):
    session = Session(report_root=tmp_path)
    csv = tmp_path / "data.csv"
    csv.write_text("x,y\n1,a\n2,b\n3,c\n")
    binary = tmp_path / "data.bin"
    binary.write_bytes(bytes(range(256)) * 11)
    try:
        assert "600 GB" in ui.calculate(session, *DEFAULTS)[1]
        assert ui.load_data(session, [csv])[1].shape == (3, 2)
        frames = list(ui.run_blocks(session, LEVELS, 2))
        assert "100%" in frames[-1][1] and len(frames[-1][2]) == 5
        assert any("blocks verified" in frame[1] for frame in frames)
        assert "removed" in ui.fail_disk(session, 1)[1]
        assert "verified" in ui.rebuild(session)[1]
        assert "verified" in ui.reconstruct(session, 2)[1]
        frames = list(ui.run_files(session, LEVELS, 1, "Files", [str(binary)], None))
        assert frames[-1][2]["Processed bytes"].tolist() == ["2,816"] * 5
        assert len(ui.reports_view(session)[0]) == 10
        assert len(ui.load_performance(session)[1]) == 5
        assert "[Verified]" in Path(ui.save_log(session)["value"]).read_text(encoding="utf-8")
        assert all(Path(p).read_bytes().startswith(b"\x89PNG") for p in ui.graphs(session)[1:4])
        _, archive, paths, _ = ui.export_report(session)
        with ZipFile(archive) as bundle:
            assert len(paths) == len(bundle.namelist()) == 6
            for file in map(Path, paths):
                assert bundle.read(file.name) == file.read_bytes()
            assert json.loads(bundle.read("config.json"))["sim_mode"] == "File-Level"
    finally:
        session.close()

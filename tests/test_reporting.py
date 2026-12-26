"""Check exported files against a real, small file-level run."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from modules.data_analysis import REQUIRED_REPORT_COLUMNS, append_run, create_empty_report_df
from modules.raid_simulation import run_file_level_simulation
from modules.reporting import export_report, save_config, save_log, save_performance


@pytest.fixture
def run(tmp_path):
    source = tmp_path / "sample.bin"
    source.write_bytes(bytes(range(256)) * 14)
    return run_file_level_simulation("RAID 5", [str(source)], num_disks=4, strip_size_kb=1)


def test_report_downloads_are_complete_and_isolated(tmp_path, run):
    report = append_run(None, {
        "RAID Type": run["raid_type"],
        "TotalTime_s": run["total_access_time"],
        "ReadTime_s": run["read_time"],
        "WriteTime_s": run["write_time"],
        "IOPS_effective": run["total_iops"],
        "Dataset Size": run["total_data_bytes"] / (1024 * 1024),
    })

    def export(size):
        cfg = dict(num_disks=4, disk_size_gb=size, raid_level="RAID 5",
                   rpm=15000, seek_ms=5, transfer_rate_MBps=40)
        return export_report(tmp_path / f"Session {size}", report, cfg)

    with ThreadPoolExecutor(max_workers=2) as pool:
        downloads = list(pool.map(export, [200, 400]))

    for size, (archive, files) in zip([200, 400], downloads):
        folder = tmp_path / f"Session {size}"
        assert Path(archive).parent == folder
        with ZipFile(archive) as bundle:
            assert bundle.namelist() == [
                "RAID_Report.csv", "Summary.txt", "config.json",
                "raid_comparison.png", "capacity_breakdown.png", "time_vs_size.png",
            ]
            assert files == [str(folder / name) for name in bundle.namelist()]
            for file in map(Path, files):
                assert bundle.read(file.name) == file.read_bytes()
                if file.suffix == ".png":
                    assert file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            assert json.loads(bundle.read("config.json"))["disk_size_gb"] == size
            summary = bundle.read("Summary.txt").decode("utf-8")
            assert f"Configuration: 4 disks x {size} GB" in summary
            assert "Total Recorded Runs: 1" in summary and "[RAID 5]" in summary
            assert f"IOPS_effective: mean={run['total_iops']:.4f}" in summary
        table = pd.read_csv(folder / "RAID_Report.csv")
        assert table.columns.tolist() == REQUIRED_REPORT_COLUMNS
        assert table.loc[0, "TotalTime_s"] == pytest.approx(run["total_access_time"])


def test_legacy_performance_log_and_text_download(tmp_path, run):
    path = save_performance(tmp_path, [run])
    assert Path(path).name == "raid_performance.csv"
    log = pd.read_csv(path)
    assert log.columns.tolist() == ["RAID Type", "Read Time", "Write Time", "Total IOPS"]
    assert log["RAID Type"].tolist() == ["RAID 5"]
    assert log.loc[0, "Read Time"] == pytest.approx(round(run["read_time"], 6), abs=1e-12)
    assert log.loc[0, "Write Time"] == pytest.approx(round(run["write_time"], 6), abs=1e-12)
    assert log.loc[0, "Total IOPS"] == pytest.approx(round(run["total_iops"], 2), abs=1e-9)
    content = "RAID 5 — verified"
    saved = Path(save_log(tmp_path, content))
    assert saved.name == "simulation_log.txt"
    assert saved.read_text(encoding="utf-8") == content + "\n"


def test_configuration_available_before_report_and_logs(tmp_path):
    cfg = {"raid_level": "RAID 6"}
    assert json.loads(Path(save_config(tmp_path, cfg)).read_text()) == cfg
    with pytest.raises(ValueError, match="simulation"):
        export_report(tmp_path, create_empty_report_df(), cfg)
    with pytest.raises(ValueError, match="no log entries"):
        save_log(tmp_path, "  ")
    with pytest.raises(ValueError, match="simulation"):
        save_performance(tmp_path, [])
    assert [file.name for file in tmp_path.iterdir()] == ["config.json"]

"""Integration tests of the event stream with the original RAID engine."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from modules.data_analysis import REQUIRED_REPORT_COLUMNS
from modules.raid_simulation import (
    CHUNK_ROWS,
    VirtualDiskArray,
    cleanup_parity_map,
    prepare_staging_blocks_from_paths,
)
from modules.simulation_worker import (
    benchmark_events,
    fail_raid5,
    rebuild_raid5,
    recover_raid6,
    report_row,
)


CONFIG = {
    "num_disks": 4, "disk_size_gb": 200, "strip_size_kb": 1,
    "read_ratio": 0.67, "write_ratio": 0.33, "total_iops": 1200,
}
LEVELS = ["RAID 0", "RAID 1", "RAID 5", "RAID 6", "RAID 10"]


@pytest.mark.parametrize("mode", ["Block-Level", "File-Level"])
def test_worker_progress_and_report_rows(tmp_path, mode):
    csv, txt = tmp_path / "first.csv", tmp_path / "second.txt"
    csv.write_text("id,value\n1,a\n2,b\n3,c\n")
    txt.write_text("id\tvalue\n4\td\n5\te\n")
    cfg = dict(CONFIG, sim_mode=mode, chunk_rows=2)
    events = list(benchmark_events([str(csv), str(txt)], LEVELS, cfg, dataset_rows=5))
    progress = [msg[1] for msg in events if msg[0] == "progress"]
    runs = [msg[1] for msg in events if msg[0] == "result_row"]
    assert progress == [20, 40, 60, 80, 100]
    assert [r["raid_type"] for r in runs] == LEVELS
    for run in runs:
        assert run["simulation_mode"] == mode
        assert run["files_processed"] == 2
        assert run["full_blocks"] == (2 if mode == "Block-Level" else 0)
        assert run["actual_reads"] == (3 if mode == "Block-Level" else 2)
        assert run["total_data_bytes"] / (1024**2) / run["total_access_time"] == pytest.approx(
            run["avg_throughput_mbps"]
        )
        row = report_row(run)
        assert list(row) == REQUIRED_REPORT_COLUMNS
        assert row["Dataset Size"] == 5
        assert row["IOPS_effective"] == round(run["total_iops"], 2)
    assert report_row(runs[2])["Disk Load"] == 2388
    assert report_row(runs[2])["Usable Capacity"] == 600


def test_file_content_reaches_virtual_disks(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 10
    source = tmp_path / "binary data.bin"
    source.write_bytes(payload)
    writes = {}
    original_write = VirtualDiskArray.write_at

    def record_write(self, disk_id, offset, data, *args):
        writes[disk_id] = data
        return original_write(self, disk_id, offset, data, *args)

    monkeypatch.setattr(VirtualDiskArray, "write_at", record_write)
    cfg = dict(CONFIG, sim_mode="File-Level")
    events = list(benchmark_events([str(source)], ["RAID 0"], cfg))
    assert b"".join(writes[i] for i in range(3)) == payload
    assert events[-1][1]["total_data_bytes"] == len(payload)
    assert "512 bytes" in events[-1][1]["partial_info"]


def test_concurrent_chunk_sizes_are_independent(tmp_path):
    csv = tmp_path / "rows.csv"
    csv.write_text("value\n" + "123\n" * 23)

    def run(rows):
        config = dict(CONFIG, chunk_rows=rows)
        events = list(benchmark_events([str(csv)], ["RAID 5"], config))
        return events[-1][1]["actual_reads"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, (2, 8))) == [12, 3]
    assert CHUNK_ROWS == 10_000


def test_folder_encoding_retry_does_not_duplicate_chunks(tmp_path):
    # A late non-UTF-8 byte forces a retry after the reader staged earlier chunks.
    csv, txt = tmp_path / "first.csv", tmp_path / "second.txt"
    csv.write_text("id,value\n1,first\n")
    txt.write_bytes(b"id\tvalue\n" + b"2\tABCD\n" * 5200 + b"3\t\xe9\n")
    staging, index = prepare_staging_blocks_from_paths([str(csv), str(txt)], chunk_rows=500)
    with staging:
        assert sum(block[2] for block in index) == 5202
        staging.seek(0)
        data = staging.read().decode("utf-8")
        assert data.count("1,first") == 1
        assert data.count("2,ABCD") == 5200
        assert data.count("3,é") == 1


def test_worker_propagates_errors_before_publishing_invalid_runs(tmp_path):
    missing = [str(tmp_path / "missing.csv")]
    with pytest.raises(ValueError, match="even number"):
        list(benchmark_events(missing, ["RAID 0", "RAID 10"], dict(CONFIG, num_disks=5)))
    with pytest.raises(ValueError, match="positive integer"):
        list(benchmark_events(missing, LEVELS, dict(CONFIG, chunk_rows=0)))
    with pytest.raises(FileNotFoundError):
        list(benchmark_events(missing, LEVELS, CONFIG))


def test_raid5_failure_isolated_until_rebuilt():
    first = fail_raid5(4, 64)
    second = fail_raid5(4, 64, 3)
    try:
        assert first["temp_dir"] != second["temp_dir"]
        assert not Path(first["disk_paths"][1]).exists()
        assert rebuild_raid5(first)["verified"]
        assert not Path(first["temp_dir"]).exists()
        assert Path(second["disk_paths"][1]).exists()
        assert rebuild_raid5(second)["verified"]
        assert not Path(second["temp_dir"]).exists()
    finally:
        cleanup_parity_map(first)
        cleanup_parity_map(second)


@pytest.mark.parametrize("missing_count", [1, 2])
def test_raid6_sample_recovery(missing_count):
    result = recover_raid6(6, missing_count)
    assert result["verified"]
    assert result["reconstructed_blocks"] == missing_count
    assert result["reconstructed_bytes"] > 0
    with pytest.raises(ValueError):
        recover_raid6(6, 3)

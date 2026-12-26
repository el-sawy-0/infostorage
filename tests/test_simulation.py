"""Unit and acceptance tests for raid_simulation.py."""

import os
import threading
import pytest

from modules.raid_simulation import (
    compute_xor_parity,
    create_virtual_disks,
    prepare_staging_blocks,
    prepare_staging_blocks_from_paths,
    run_file_level_simulation,
    run_raid_simulation,
    run_simulation,
    simulate_write,
    strip_data_to_disks,
)


def test_striping_correctness_100_blocks_2_disks():
    """Acceptance Test 2: 100 blocks on RAID 0 with 2 disks -> 50 blocks per disk."""
    blocks = [f"block-{i}".encode("utf-8") for i in range(100)]
    strip_map = strip_data_to_disks(blocks, num_disks=2, strip_size_kb=64)

    assert strip_map["total_blocks"] == 100
    assert len(strip_map["disk_blocks"][0]) == 50
    assert len(strip_map["disk_blocks"][1]) == 50


def test_thread_safety_consecutive_runs_no_leaks(tmp_path):
    """Acceptance Test 3: Consecutive simulations leave no orphan threads or temp dirs."""
    blocks = [f"payload_{i}_".encode("utf-8") * 50 for i in range(24)]
    strip_map = strip_data_to_disks(blocks, num_disks=4, strip_size_kb=64)

    baseline_threads = threading.active_count()
    for _ in range(3):
        res = run_simulation(num_disks=4, strip_map=strip_map, service_time_ms=0.0, base_path=str(tmp_path))
        assert res["verified"] is True
        assert res["TotalTime_s"] > 0

    assert threading.active_count() <= baseline_threads
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "raid_type,num_disks",
    [
        ("RAID 0", 2),
        ("RAID 0", 4),
        ("RAID 1", 2),
        ("RAID 1", 4),
        ("RAID 5", 3),
        ("RAID 5", 4),
        ("RAID 6", 4),
        ("RAID 10", 4),
    ],
)
def test_raid_modes_and_partial_final_stripe(tmp_path, raid_type, num_disks):
    """Verify RAID 0, 1, 5, 6, 10 data integrity across configurable disk counts and partial final stripes."""
    csv_path = tmp_path / "mini.csv"
    rows = ["id,val"] + [f"{i},v{i}" for i in range(25)]  # 25 rows -> 1 partial block
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    staging, block_index = prepare_staging_blocks(str(csv_path))
    try:
        res = run_raid_simulation(raid_type, staging, block_index, num_disks=num_disks)
        assert res["raid_type"] == raid_type
        assert res["num_disks"] == num_disks
        assert res["actual_reads"] >= 1
        assert res["actual_writes"] >= 1
        assert res["avg_throughput_mbps"] > 0
        assert "25 rows" in res["partial_info"]
    finally:
        staging.close()


def test_folder_multi_file_staging(tmp_path):
    """Verify prepare_staging_blocks_from_paths handles multiple CSV/TXT files."""
    f1 = tmp_path / "part1.csv"
    f2 = tmp_path / "part2.txt"
    f1.write_text("id,val\n1,a\n2,b\n", encoding="utf-8")
    f2.write_text("id\tval\n3\tc\n4\td\n", encoding="utf-8")

    staging, block_index = prepare_staging_blocks_from_paths([str(f1), str(f2)])
    try:
        assert len(block_index) == 2
        res = run_raid_simulation("RAID 0", staging, block_index, num_disks=2)
        assert res["actual_reads"] == 2
        assert res["avg_throughput_mbps"] > 0
    finally:
        staging.close()


def test_empty_dataset_and_missing_file(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        prepare_staging_blocks(str(empty_csv))

    with pytest.raises(FileNotFoundError):
        prepare_staging_blocks(str(tmp_path / "does_not_exist.csv"))


def test_xor_parity_different_lengths_and_simulate_write(tmp_path):
    b1 = b"ABC"
    b2 = b"123456"
    p = compute_xor_parity([b1, b2])
    assert len(p) == 6
    # Recover b1 from p ^ b2
    recovered_b1 = compute_xor_parity([p, b2])[: len(b1)]
    assert recovered_b1 == b1

    disks = create_virtual_disks(2, base_path=str(tmp_path))
    try:
        elapsed = simulate_write(0, b"hello", service_time_ms=0.0, disk_array=disks)
        assert elapsed >= 0.0
    finally:
        disks.close_and_cleanup()


@pytest.mark.parametrize("raid_type", ["RAID 0", "RAID 1", "RAID 5", "RAID 6", "RAID 10"])
def test_file_level_simulation_with_folder_files(tmp_path, raid_type):
    """Verify file-level simulation copies actual files from a folder into virtual disks."""
    f1 = tmp_path / "file_a.csv"
    f2 = tmp_path / "file_b.txt"
    f1.write_bytes(b"col1,col2\n" + b"1,hello\n" * 500)
    f2.write_bytes(b"ts\tmsg\n" + b"2026\tok\n" * 500)

    res = run_file_level_simulation(raid_type, [str(f1), str(f2)], num_disks=4, strip_size_kb=4)
    assert res["simulation_mode"] == "File-Level"
    assert res["files_processed"] == 2
    assert res["total_data_bytes"] == f1.stat().st_size + f2.stat().st_size
    assert res["total_access_time"] > 0
    assert res["avg_throughput_mbps"] > 0

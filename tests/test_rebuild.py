"""Unit and acceptance tests for RAID 5 failure & XOR rebuild recovery."""

import os
import pytest

from modules.raid_simulation import (
    cleanup_parity_map,
    compute_q_parity,
    compute_xor_parity,
    reconstruct_raid6_stripe,
    run_simulation,
    simulate_rebuild,
    strip_data_to_disks,
)


def test_raid5_rebuild_correctness_after_disk_deletion(tmp_path):
    """Acceptance Test 4: Delete one virtual disk in RAID 5, rebuild it, verify exact data."""
    blocks = [f"stripe_block_{i}_content_".encode("utf-8") * (i % 5 + 1) for i in range(11)]
    strip_map = strip_data_to_disks(blocks, num_disks=4, strip_size_kb=64)

    sim_res = run_simulation(
        num_disks=4,
        strip_map=strip_map,
        service_time_ms=0.0,
        simulate_parity=True,
        keep_disks=True,
        base_path=str(tmp_path),
    )
    parity_map = sim_res["parity_map"]
    try:
        for failed_id in (0, 2):
            failed_path = parity_map["disk_paths"][failed_id]
            original_bytes = open(failed_path, "rb").read()
            os.remove(failed_path)
            assert not os.path.exists(failed_path)

            rebuild_res = simulate_rebuild(failed_id, parity_map, service_time_ms=0.0)
            assert rebuild_res["verified"] is True
            assert rebuild_res["rebuild_time"] > 0
            assert os.path.isfile(failed_path)
            assert open(failed_path, "rb").read() == original_bytes
    finally:
        cleanup_parity_map(parity_map)


def test_rebuild_fails_gracefully_on_multiple_missing_disks(tmp_path):
    blocks = [f"b_{i}".encode("utf-8") for i in range(9)]
    strip_map = strip_data_to_disks(blocks, num_disks=4, strip_size_kb=64)
    sim_res = run_simulation(
        num_disks=4,
        strip_map=strip_map,
        simulate_parity=True,
        keep_disks=True,
        base_path=str(tmp_path),
    )
    parity_map = sim_res["parity_map"]
    try:
        os.remove(parity_map["disk_paths"][0])
        os.remove(parity_map["disk_paths"][1])
        with pytest.raises(RuntimeError, match="multiple disks missing"):
            simulate_rebuild(0, parity_map)
    finally:
        cleanup_parity_map(parity_map)


def test_rebuild_invalid_arguments():
    with pytest.raises(ValueError):
        simulate_rebuild(0, {})
    with pytest.raises(ValueError):
        simulate_rebuild(5, {"raid_type": "RAID 5", "num_disks": 4, "disk_paths": [], "stripes": []})


def test_raid6_dual_parity_reconstruction():
    """Verify RAID 6 P+Q parity reconstructs 1 or 2 missing data blocks byte-for-byte."""
    data = [
        b"RAID6_disk0_alpha_payload_1234",
        b"RAID6_disk1_beta_payload_56",
        b"RAID6_disk2_gamma_payload_999999",
        b"RAID6_disk3_delta_payload_00",
    ]
    p = compute_xor_parity(data)
    q = compute_q_parity(data)
    lengths = {i: len(b) for i, b in enumerate(data)}

    # 1 missing data block (recovered via P, and via Q alone)
    surviving_1 = {i: b for i, b in enumerate(data) if i != 2}
    rec_p = reconstruct_raid6_stripe(surviving_1, 4, p, None, [2], lengths)
    assert rec_p[2] == data[2]
    rec_q = reconstruct_raid6_stripe(surviving_1, 4, None, q, [2], lengths)
    assert rec_q[2] == data[2]

    # 2 simultaneous missing data blocks (disks 0 and 3)
    surviving_2 = {i: b for i, b in enumerate(data) if i not in (0, 3)}
    rec_2 = reconstruct_raid6_stripe(surviving_2, 4, p, q, [0, 3], lengths)
    assert rec_2[0] == data[0]
    assert rec_2[3] == data[3]

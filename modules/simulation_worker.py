"""Bridge the simulator's synchronous callbacks to one event stream per Gradio job."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable, Iterator

from modules.raid_calculations import (
    disk_load,
    normalize_raid_level,
    service_time_ms as calculate_service_time_ms,
    usable_capacity_gb,
)
from modules.raid_simulation import (
    CHUNK_ROWS,
    cleanup_parity_map,
    compute_q_parity,
    compute_xor_parity,
    prepare_staging_blocks,
    prepare_staging_blocks_from_paths,
    reconstruct_raid6_stripe,
    run_file_level_simulation,
    run_raid_simulation,
    run_simulation,
    simulate_rebuild,
    strip_data_to_disks,
)


def benchmark_events(
    file_paths: list[str], selected_raids: list[str], cfg: dict, dataset_rows: int = 0
) -> Iterator[tuple]:
    """Yield status, log, progress (0–100) and result_row events. Propagate errors."""
    paths = [os.fspath(p) for p in file_paths]
    levels = [normalize_raid_level(r) for r in selected_raids]
    config = cfg.copy()
    messages = queue.SimpleQueue()
    stopped = threading.Event()
    last_update = {}

    def emit(kind, *values, final=False):
        if stopped.is_set():
            raise InterruptedError("The simulation was cancelled.")
        # Very small chunks can generate thousands of events. Always send the
        # last batch for each RAID level, including when it runs in under 0.1 s.
        if kind in ("status", "progress") and not final:
            now = time.monotonic()
            if now - last_update.get(kind, -1) < 0.1:
                return
            last_update[kind] = now
        messages.put((kind, *values))

    def worker():
        try:
            _benchmark(paths, levels, config, dataset_rows, emit)
        except Exception as exc:
            messages.put(("error", exc))
        finally:
            messages.put(None)

    thread = threading.Thread(target=worker, name="RAID benchmark", daemon=True)
    thread.start()
    try:
        while (message := messages.get()) is not None:
            if message[0] == "error":
                raise message[1]
            yield message
    finally:
        stopped.set()
        thread.join()


def _benchmark(
    paths: list[str], levels: list[str], cfg: dict, dataset_rows: int, emit: Callable
) -> None:
    if not paths:
        raise ValueError("Select files or a folder before running a simulation.")
    if not levels:
        raise ValueError("Select at least one RAID level.")
    mode = cfg.get("sim_mode", "Block-Level")
    if mode not in ("Block-Level", "File-Level"):
        raise ValueError(f"Unknown simulation mode: {mode}")

    # Validate every selected level before staging data or publishing results.
    disks = cfg["num_disks"]
    theoretical_service_time = calculate_service_time_ms(
        cfg["seek_ms"],
        cfg["rpm"],
        cfg["io_size_bytes"],
        cfg["transfer_rate_MBps"],
    )
    capacities = {r: usable_capacity_gb(disks, cfg["disk_size_gb"], r) for r in levels}
    loads = {
        r: disk_load(cfg["total_iops"], cfg["read_ratio"], cfg["write_ratio"], r)
        for r in levels
    }
    staging = None
    try:
        if mode == "Block-Level":
            rows = cfg.get("chunk_rows", CHUNK_ROWS)
            if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
                raise ValueError("Rows per block must be a positive integer.")
            emit("log", f"Staging {len(paths)} file(s) in {rows:,}-row blocks outside the I/O timer.")
            options = {"chunk_rows": rows, "status_cb": lambda text: emit("status", text)}
            if len(paths) == 1:
                staging, index = prepare_staging_blocks(paths[0], **options)
            else:
                staging, index = prepare_staging_blocks_from_paths(paths, **options)
            dataset_rows = sum(meta[2] for meta in index)
            staged_bytes = sum(meta[1] for meta in index)

        for i, raid in enumerate(levels):
            def progress(done, total, mode_index=i, name=raid):
                percent = (mode_index + done / total) * 100 / len(levels)
                units = "chunks" if mode == "File-Level" else "blocks"
                emit("progress", percent, f"{name} · {done:,}/{total:,} {units} verified", final=done == total)

            if mode == "File-Level":
                emit("log", f"Copying {len(paths)} file(s) into {raid} across {disks} disks.")
                result = run_file_level_simulation(
                    raid,
                    paths,
                    num_disks=disks,
                    strip_size_kb=cfg["strip_size_kb"],
                    service_time_ms=theoretical_service_time,
                    progress_cb=progress,
                )
                # File simulation passes byte lengths in the staging row-count slot.
                result["partial_info"] = result["partial_info"].replace(" rows", " bytes")
            else:
                emit("log", f"Running {raid} across {disks} disks with {len(index):,} blocks.")
                result = run_raid_simulation(
                    raid,
                    staging,
                    index,
                    progress_cb=progress,
                    num_disks=disks,
                    service_time_ms=theoretical_service_time,
                )
                
                result["total_data_bytes"] = staged_bytes
            result.update(
                disk_load=loads[raid], usable_capacity=capacities[raid],
                dataset_rows=dataset_rows, simulation_mode=mode, files_processed=len(paths),
            )
            emit("result_row", result)
    finally:
        if staging is not None:
            staging.close()


def report_row(result: dict) -> dict:
    """Use the original report column names, units and rounding."""
    return {
        "RAID Type": result["raid_type"],
        "TotalTime_s": round(result["total_access_time"], 6),
        "ReadTime_s": round(result["read_time"], 6),
        "WriteTime_s": round(result["write_time"], 6),
        "IOPS_effective": round(result["total_iops"], 2),
        "Avg Throughput (MB/s)": round(result["avg_throughput_mbps"], 4),
        "Total Access Time": round(result["total_access_time"], 6),
        "Number of Disks": result["num_disks"],
        "Dataset Size": result["dataset_rows"],
        "Disk Load": round(result["disk_load"], 2),
        "Usable Capacity": round(result["usable_capacity"], 2),
        "Rebuild Time": None,
    }


def fail_raid5(num_disks: int, strip_size_kb: int, failed_disk_id: int = 1) -> dict:
    """Create an isolated demonstration array and remove one of its disk files."""
    if num_disks < 3:
        raise ValueError("RAID 5 failure simulation requires at least 3 disks.")
    if type(failed_disk_id) is not int or not 0 <= failed_disk_id < num_disks:
        raise ValueError(f"Select a disk from 0 through {num_disks - 1}.")
    blocks = [
        f"raid5_block_{i}_payload_data_for_recovery_verification".encode()
        for i in range(max(num_disks * 3, 12))
    ]
    strip_map = strip_data_to_disks(blocks, num_disks, strip_size_kb)
    result = run_simulation(num_disks, strip_map, simulate_parity=True, keep_disks=True)
    parity_map = result["parity_map"]
    try:
        os.remove(parity_map["disk_paths"][failed_disk_id])
    except OSError:
        cleanup_parity_map(parity_map)
        raise
    parity_map["failed_disk_id"] = failed_disk_id
    return parity_map


def rebuild_raid5(parity_map: dict | None) -> dict:
    """Rebuild the lost disk. Keep a failed attempt available for retry or reset."""
    if not parity_map:
        raise ValueError("Simulate a RAID 5 disk failure before rebuilding.")
    result = simulate_rebuild(parity_map["failed_disk_id"], parity_map)
    cleanup_parity_map(parity_map)
    return result


def recover_raid6(num_disks: int, missing_count: int = 2) -> dict:
    """Verify recovery of one or two missing data blocks in a sample RAID 6 stripe."""
    if num_disks < 4:
        raise ValueError("RAID 6 requires at least 4 disks.")
    if missing_count not in (1, 2):
        raise ValueError("Select one or two missing data blocks for RAID 6.")
    count = num_disks - 2
    data = [f"raid6_block_{i}_".encode() + bytes(range(1 + i % 32)) for i in range(count)]
    p, q = compute_xor_parity(data), compute_q_parity(data)
    missing = [0, count - 1] if missing_count == 2 else [count - 1]
    surviving = {i: block for i, block in enumerate(data) if i not in missing}
    lengths = {i: len(block) for i, block in enumerate(data)}
    start = time.perf_counter()
    recovered = reconstruct_raid6_stripe(surviving, count, p, q, missing, lengths)
    elapsed = time.perf_counter() - start
    if recovered != {i: data[i] for i in missing}:
        raise RuntimeError("RAID 6 reconstruction failed byte verification.")
    return {
        "verified": True,
        "reconstructed_bytes": sum(map(len, recovered.values())),
        "reconstructed_blocks": len(recovered),
        "rebuild_time": elapsed,
        "status": f"RAID 6 stripe verified byte for byte ({len(recovered)} recovered).",
    }

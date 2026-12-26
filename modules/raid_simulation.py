"""
RAID Storage Simulation Engine.

Preserves the existing VirtualDiskArray, XOR parity logic, threaded I/O,
chunked CSV staging, bounded batch processing, and byte-for-byte verification,
while generalizing disk counts and adding real RAID 5 failure & rebuild recovery.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import shutil
import tempfile
import threading
import time
from typing import Callable, Optional

import pandas as pd


CHUNK_ROWS = 10000          # Logical block row count for CSV streaming
BATCH_BLOCKS = 12           # Bounded batch size to keep RAM usage low


def compute_xor_parity(blocks: list[bytes]) -> bytes:
    """
    Compute XOR parity for a list of byte blocks with zero-padding for shorter blocks.
    Uses int.from_bytes for fast vectorized-like XOR in Python.
    """
    if not blocks:
        raise ValueError("Cannot compute XOR parity of an empty block list.")
    max_len = max(len(b) for b in blocks)
    parity_int = 0
    for b in blocks:
        padded = b.ljust(max_len, b"\x00")
        parity_int ^= int.from_bytes(padded, "little")
    return parity_int.to_bytes(max_len, "little")


_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("Cannot invert 0 in GF(2^8).")
    return _GF_EXP[255 - _GF_LOG[a]]


def compute_q_parity(blocks: list[bytes]) -> bytes:
    """
    Compute secondary Q parity for RAID 6 dual-parity stripes over GF(2^8)
    using Reed-Solomon coefficients g^i (primitive poly 0x11d).
    """
    if not blocks:
        raise ValueError("Cannot compute Q parity of an empty block list.")
    max_len = max(len(b) for b in blocks)
    out = bytearray(max_len)
    for idx, b in enumerate(blocks):
        coeff = _GF_EXP[idx % 255]
        padded = b.ljust(max_len, b"\x00")
        for pos, byte in enumerate(padded):
            if byte:
                out[pos] ^= _gf_mul(coeff, byte)
    return bytes(out)


def reconstruct_raid6_stripe(
    surviving_data: dict[int, bytes],
    num_data_disks: int,
    p_parity: Optional[bytes],
    q_parity: Optional[bytes],
    missing_indices: list[int],
    block_lengths: dict[int, int],
) -> dict[int, bytes]:
    """
    Reconstruct 1 or 2 missing data blocks in a RAID 6 stripe using P (XOR) and Q (GF(2^8)) parity.
    Returns a dict mapping each missing data index to its exact reconstructed bytes.
    """
    if len(missing_indices) == 0:
        return {}
    if len(missing_indices) > 2:
        raise RuntimeError(
            f"Cannot reconstruct RAID 6 stripe: {len(missing_indices)} data blocks missing (max 2)."
        )

    if len(missing_indices) == 1:
        m = missing_indices[0]
        if p_parity is not None:
            others = [surviving_data[i] for i in range(num_data_disks) if i != m]
            rec = compute_xor_parity(others + [p_parity])
            return {m: rec[: block_lengths[m]]}
        if q_parity is not None:
            max_len = max([len(q_parity)] + [len(b) for b in surviving_data.values()])
            q_rem = bytearray(q_parity.ljust(max_len, b"\x00"))
            for i in range(num_data_disks):
                if i == m:
                    continue
                coeff = _GF_EXP[i % 255]
                padded = surviving_data[i].ljust(max_len, b"\x00")
                for pos, byte in enumerate(padded):
                    if byte:
                        q_rem[pos] ^= _gf_mul(coeff, byte)
            inv_c = _gf_inv(_GF_EXP[m % 255])
            rec = bytes(_gf_mul(inv_c, b) for b in q_rem)
            return {m: rec[: block_lengths[m]]}
        raise RuntimeError("Neither P nor Q parity available for RAID 6 single-block recovery.")

    # 2 missing data blocks: solve 2x2 system over GF(2^8)
    if p_parity is None or q_parity is None:
        raise RuntimeError("Both P and Q parity are required to reconstruct 2 missing RAID 6 data blocks.")
    x, y = sorted(missing_indices)
    max_len = max([len(p_parity), len(q_parity)] + [len(b) for b in surviving_data.values()])

    p_xy = bytearray(p_parity.ljust(max_len, b"\x00"))
    q_xy = bytearray(q_parity.ljust(max_len, b"\x00"))
    for i in range(num_data_disks):
        if i in (x, y):
            continue
        coeff = _GF_EXP[i % 255]
        padded = surviving_data[i].ljust(max_len, b"\x00")
        for pos, byte in enumerate(padded):
            if byte:
                p_xy[pos] ^= byte
                q_xy[pos] ^= _gf_mul(coeff, byte)

    gx = _GF_EXP[x % 255]
    gy = _GF_EXP[y % 255]
    denom_inv = _gf_inv(gx ^ gy)

    rec_x = bytearray(max_len)
    rec_y = bytearray(max_len)
    for pos in range(max_len):
        # D_x = (q_xy ^ gy * p_xy) / (gx ^ gy), D_y = p_xy ^ D_x
        dx = _gf_mul(q_xy[pos] ^ _gf_mul(gy, p_xy[pos]), denom_inv)
        dy = p_xy[pos] ^ dx
        rec_x[pos] = dx
        rec_y[pos] = dy

    return {
        x: bytes(rec_x[: block_lengths[x]]),
        y: bytes(rec_y[: block_lengths[y]]),
    }


class VirtualDiskArray:
    """
    Simulates N virtual disks using temporary binary files on disk.
    Each disk has its own threading.Lock for thread-safe seek + read/write.
    """

    def __init__(self, num_disks: int = 4, base_path: Optional[str] = None) -> None:
        if isinstance(num_disks, bool) or not isinstance(num_disks, int) or num_disks < 1:
            raise ValueError(f"num_disks must be a positive integer, got {num_disks!r}.")
        self.num_disks = num_disks
        if base_path is not None:
            os.makedirs(base_path, exist_ok=True)
            self.temp_dir = tempfile.mkdtemp(prefix="raid_sim_", dir=base_path)
        else:
            self.temp_dir = tempfile.mkdtemp(prefix="raid_sim_")
        self.paths = [os.path.join(self.temp_dir, f"disk_{i}.bin") for i in range(num_disks)]
        self.files = [open(p, "w+b") for p in self.paths]
        self.locks = [threading.Lock() for _ in range(num_disks)]
        self.offsets = [0] * num_disks

    def allocate_write(self, disk_id: int, length: int) -> int:
        """Reserve a byte offset for writing on a specific virtual disk."""
        offset = self.offsets[disk_id]
        self.offsets[disk_id] += length
        return offset

    def write_at(self, disk_id: int, offset: int, data: bytes, service_time_ms: float = 0.0) -> float:
        """Write a block at a specific offset on disk_id and return elapsed write time (s)."""
        t0 = time.perf_counter()
        if service_time_ms > 0:
            time.sleep(service_time_ms / 1000.0)
        with self.locks[disk_id]:
            f = self.files[disk_id]
            f.seek(offset)
            f.write(data)
            f.flush()
        return time.perf_counter() - t0

    def read_at(self, disk_id: int, offset: int, length: int, service_time_ms: float = 0.0) -> tuple[bytes, float]:
        """Read a block of exact length from disk_id and return (data, elapsed_time_s)."""
        t0 = time.perf_counter()
        if service_time_ms > 0:
            time.sleep(service_time_ms / 1000.0)
        with self.locks[disk_id]:
            f = self.files[disk_id]
            f.seek(offset)
            data = f.read(length)
        return data, time.perf_counter() - t0

    def close_files(self) -> None:
        """Close all open virtual disk file handles without deleting the directory."""
        for f in self.files:
            if f is not None and not f.closed:
                try:
                    f.close()
                except OSError:
                    pass

    def close_and_cleanup(self) -> None:
        """Close all file handles and remove the temporary directory."""
        self.close_files()
        shutil.rmtree(self.temp_dir, ignore_errors=True)


def create_virtual_disks(num_disks: int, base_path: Optional[str] = None) -> VirtualDiskArray:
    """Create and return a VirtualDiskArray with `num_disks` virtual disk files."""
    return VirtualDiskArray(num_disks=num_disks, base_path=base_path)


def prepare_staging_blocks(
    csv_path: str,
    status_cb: Optional[Callable[[str], None]] = None,
    max_rows: Optional[int] = None,
    *,
    chunk_rows: int = CHUNK_ROWS,
) -> tuple[tempfile.TemporaryFile, list[tuple[int, int, int, bool]]]:
    """
    Stream a CSV or TXT delimited file in blocks (10,000 rows by default) into a
    single temporary staging file outside the I/O timer.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    if os.path.getsize(csv_path) == 0:
        raise ValueError("Dataset file is empty (0 bytes).")

    staging_file = tempfile.TemporaryFile(mode="w+b")
    block_index: list[tuple[int, int, int, bool]] = []
    offset = 0
    last_err = None

    for enc in ("utf-8-sig", "latin-1"):
        try:
            read_kwargs: dict = {"chunksize": chunk_rows, "encoding": enc}
            if max_rows is not None:
                read_kwargs["nrows"] = max_rows
            if csv_path.lower().endswith(".txt"):
                read_kwargs["sep"] = None
                read_kwargs["engine"] = "python"

            reader = pd.read_csv(csv_path, **read_kwargs)
            first_chunk = next(reader, None)
            if first_chunk is None or first_chunk.empty:
                raise ValueError("Dataset file is empty or contains no data rows.")

            chunks_iter = _prepend_first(first_chunk, reader)
            for idx, chunk in enumerate(chunks_iter):
                row_count = len(chunk)
                is_full = row_count == chunk_rows
                raw_bytes = chunk.to_csv(index=False).encode("utf-8")
                staging_file.write(raw_bytes)
                length = len(raw_bytes)
                block_index.append((offset, length, row_count, is_full))
                offset += length
                if status_cb and (idx % 5 == 0):
                    status_cb(f"Preparing dataset blocks... ({idx + 1} blocks serialized)")
            return staging_file, block_index
        except UnicodeDecodeError as e:
            last_err = e
            staging_file.seek(0)
            staging_file.truncate(0)
            block_index.clear()
            offset = 0
        except Exception as e:
            staging_file.close()
            raise e

    staging_file.close()
    raise ValueError(f"Could not decode dataset file: {last_err}")


def _prepend_first(first_item, iterator):
    """Yield first_item followed by all remaining items from iterator."""
    yield first_item
    for item in iterator:
        yield item


def load_batch_from_staging(
    staging_file,
    batch_meta: list[tuple[int, int, int, bool]],
) -> list[bytes]:
    """Load a bounded batch of serialized blocks from the staging file."""
    blocks = []
    for offset, length, _, _ in batch_meta:
        staging_file.seek(offset)
        blocks.append(staging_file.read(length))
    return blocks


def prepare_staging_blocks_from_paths(
    file_paths: list[str],
    status_cb: Optional[Callable[[str], None]] = None,
    max_rows: Optional[int] = None,
    *,
    chunk_rows: int = CHUNK_ROWS,
) -> tuple[tempfile.TemporaryFile, list[tuple[int, int, int, bool]]]:
    """
    Stream one or more CSV/TXT delimited files in blocks (10,000 rows by default)
    into a single temporary staging file outside the I/O timer.
    """
    if not file_paths:
        raise ValueError("No dataset files provided.")

    staging_file = tempfile.TemporaryFile(mode="w+b")
    block_index: list[tuple[int, int, int, bool]] = []
    offset = 0
    total_blocks = 0

    try:
        for path in file_paths:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Dataset file not found: {path}")
            if os.path.getsize(path) == 0:
                raise ValueError(f"Dataset file is empty (0 bytes): {path}")

            decoded = False
            last_err = None
            file_start, first_block = offset, total_blocks
            for enc in ("utf-8-sig", "latin-1"):
                try:
                    read_kwargs: dict = {"chunksize": chunk_rows, "encoding": enc}
                    if max_rows is not None:
                        read_kwargs["nrows"] = max_rows
                    if path.lower().endswith(".txt"):
                        read_kwargs["sep"] = None
                        read_kwargs["engine"] = "python"

                    reader = pd.read_csv(path, **read_kwargs)
                    first_chunk = next(reader, None)
                    if first_chunk is None or first_chunk.empty:
                        raise ValueError("Dataset file is empty or contains no data rows.")

                    for chunk in _prepend_first(first_chunk, reader):
                        row_count = len(chunk)
                        is_full = row_count == chunk_rows
                        raw_bytes = chunk.to_csv(index=False).encode("utf-8")
                        staging_file.write(raw_bytes)
                        length = len(raw_bytes)
                        block_index.append((offset, length, row_count, is_full))
                        offset += length
                        total_blocks += 1
                        if status_cb and (total_blocks % 5 == 1):
                            status_cb(f"Preparing dataset blocks... ({total_blocks} blocks serialized)")
                    decoded = True
                    break
                except UnicodeDecodeError as e:
                    last_err = e
                    # A decode error can occur after several chunks. Retry this
                    # file without duplicating rows or losing earlier files.
                    staging_file.seek(file_start)
                    staging_file.truncate()
                    del block_index[first_block:]
                    offset, total_blocks = file_start, first_block
                    continue
            if not decoded:
                raise ValueError(f"Could not decode dataset file {path}: {last_err}")

        return staging_file, block_index
    except Exception:
        staging_file.close()
        raise


def _validate_raid_disk_count(raid_type: str, num_disks: int) -> None:
    if isinstance(num_disks, bool) or not isinstance(num_disks, int) or num_disks < 2:
        raise ValueError(f"{raid_type} requires at least 2 disks, got {num_disks}.")
    if raid_type == "RAID 1" and num_disks % 2 != 0:
        raise ValueError(f"RAID 1 requires an even number of disks (>= 2), got {num_disks}.")
    if raid_type == "RAID 5" and num_disks < 3:
        raise ValueError(f"RAID 5 requires at least 3 disks, got {num_disks}.")
    if raid_type == "RAID 6" and num_disks < 4:
        raise ValueError(f"RAID 6 requires at least 4 disks, got {num_disks}.")
    if raid_type == "RAID 10" and (num_disks < 4 or num_disks % 2 != 0):
        raise ValueError(f"RAID 10 requires an even number of disks (>= 4), got {num_disks}.")


def run_raid_simulation(
    raid_type: str,
    staging_file,
    block_index: list[tuple[int, int, int, bool]],
    progress_cb: Optional[Callable[[int, int], None]] = None,
    num_disks: int = 4,
    service_time_ms: float = 0.0,
) -> dict:
    """
    Run bounded-batch threaded RAID 0, RAID 1, or RAID 5 simulation on staged blocks.
    Supports configurable `num_disks` while preserving original 4-disk behavior.
    """
    _validate_raid_disk_count(raid_type, num_disks)
    if not block_index:
        raise ValueError("Cannot run simulation on an empty dataset (0 blocks).")

    disks = VirtualDiskArray(num_disks=num_disks)
    total_blocks = len(block_index)
    total_write_time = 0.0
    total_read_time = 0.0
    actual_writes = 0
    actual_reads = 0
    total_data_bytes = 0
    block_records: list[dict] = []

    try:
        with ThreadPoolExecutor(max_workers=num_disks) as executor:
            stripe_idx = 0
            for batch_start in range(0, total_blocks, BATCH_BLOCKS):
                batch_meta = block_index[batch_start: batch_start + BATCH_BLOCKS]
                batch_bytes = load_batch_from_staging(staging_file, batch_meta)
                total_data_bytes += sum(len(b) for b in batch_bytes)

                if raid_type == "RAID 0":
                    for round_start in range(0, len(batch_bytes), num_disks):
                        sub_bytes = batch_bytes[round_start: round_start + num_disks]
                        sub_meta = batch_meta[round_start: round_start + num_disks]
                        locations = []

                        t_w0 = time.perf_counter()
                        write_futures = []
                        for i, data in enumerate(sub_bytes):
                            global_idx = batch_start + round_start + i
                            d_id = global_idx % num_disks
                            off = disks.allocate_write(d_id, len(data))
                            locations.append((d_id, off, len(data)))
                            write_futures.append(
                                executor.submit(disks.write_at, d_id, off, data, service_time_ms)
                            )
                        w_times = [fut.result() for fut in write_futures]
                        total_write_time += time.perf_counter() - t_w0
                        actual_writes += len(sub_bytes)

                        t_r0 = time.perf_counter()
                        read_futures = [
                            executor.submit(disks.read_at, d_id, off, orig_len, service_time_ms)
                            for (d_id, off, orig_len) in locations
                        ]
                        read_results = [fut.result() for fut in read_futures]
                        total_read_time += time.perf_counter() - t_r0
                        actual_reads += len(sub_bytes)

                        read_back = [res[0] for res in read_results]
                        r_times = [res[1] for res in read_results]
                        if read_back != sub_bytes:
                            raise RuntimeError("RAID 0 data verification failed!")

                        for i, meta in enumerate(sub_meta):
                            block_records.append({
                                "rows": meta[2],
                                "is_full_block": meta[3],
                                "write_time": w_times[i],
                                "read_time": r_times[i],
                                "block_latency": w_times[i] + r_times[i],
                            })

                elif raid_type == "RAID 1":
                    num_pairs = num_disks // 2
                    for round_start in range(0, len(batch_bytes), num_pairs):
                        sub_bytes = batch_bytes[round_start: round_start + num_pairs]
                        sub_meta = batch_meta[round_start: round_start + num_pairs]
                        pair_locations = []

                        t_w0 = time.perf_counter()
                        future_pairs = []
                        for i, data in enumerate(sub_bytes):
                            global_idx = batch_start + round_start + i
                            pair_idx = global_idx % num_pairs
                            d1, d2 = 2 * pair_idx, 2 * pair_idx + 1
                            off1 = disks.allocate_write(d1, len(data))
                            off2 = disks.allocate_write(d2, len(data))
                            pair_locations.append((d1, off1, len(data)))
                            f1 = executor.submit(disks.write_at, d1, off1, data, service_time_ms)
                            f2 = executor.submit(disks.write_at, d2, off2, data, service_time_ms)
                            future_pairs.append((f1, f2))

                        w_times = [max(f1.result(), f2.result()) for f1, f2 in future_pairs]
                        total_write_time += time.perf_counter() - t_w0
                        actual_writes += 2 * len(sub_bytes)

                        t_r0 = time.perf_counter()
                        read_futures = [
                            executor.submit(disks.read_at, d1, off1, orig_len, service_time_ms)
                            for (d1, off1, orig_len) in pair_locations
                        ]
                        read_results = [fut.result() for fut in read_futures]
                        total_read_time += time.perf_counter() - t_r0
                        actual_reads += len(sub_bytes)

                        read_back = [res[0] for res in read_results]
                        r_times = [res[1] for res in read_results]
                        if read_back != sub_bytes:
                            raise RuntimeError("RAID 1 data verification failed!")

                        for i, meta in enumerate(sub_meta):
                            block_records.append({
                                "rows": meta[2],
                                "is_full_block": meta[3],
                                "write_time": w_times[i],
                                "read_time": r_times[i],
                                "block_latency": w_times[i] + r_times[i],
                            })

                elif raid_type == "RAID 5":
                    data_per_stripe = num_disks - 1
                    for s_start in range(0, len(batch_bytes), data_per_stripe):
                        sub_bytes = batch_bytes[s_start: s_start + data_per_stripe]
                        sub_meta = batch_meta[s_start: s_start + data_per_stripe]
                        k = len(sub_bytes)

                        parity_disk = stripe_idx % num_disks
                        data_disks = [d for d in range(num_disks) if d != parity_disk]
                        stripe_idx += 1

                        parity_bytes = compute_xor_parity(sub_bytes)

                        data_locs = []
                        for i, data in enumerate(sub_bytes):
                            d_id = data_disks[i]
                            off = disks.allocate_write(d_id, len(data))
                            data_locs.append((d_id, off, len(data)))
                        p_off = disks.allocate_write(parity_disk, len(parity_bytes))

                        t_w0 = time.perf_counter()
                        w_futures = [
                            executor.submit(
                                disks.write_at, data_locs[i][0], data_locs[i][1], sub_bytes[i], service_time_ms
                            )
                            for i in range(k)
                        ]
                        w_futures.append(
                            executor.submit(disks.write_at, parity_disk, p_off, parity_bytes, service_time_ms)
                        )
                        for fut in w_futures:
                            fut.result()
                        stripe_write_wall = time.perf_counter() - t_w0
                        total_write_time += stripe_write_wall
                        actual_writes += k + 1

                        t_r0 = time.perf_counter()
                        r_futures = [
                            executor.submit(disks.read_at, d_id, off, orig_len, service_time_ms)
                            for (d_id, off, orig_len) in data_locs
                        ]
                        read_results = [fut.result() for fut in r_futures]
                        stripe_read_wall = time.perf_counter() - t_r0
                        total_read_time += stripe_read_wall
                        actual_reads += k

                        read_back = [res[0] for res in read_results]
                        if read_back != sub_bytes:
                            raise RuntimeError("RAID 5 data verification failed!")

                        for meta in sub_meta:
                            block_records.append({
                                "rows": meta[2],
                                "is_full_block": meta[3],
                                "write_time": stripe_write_wall,
                                "read_time": stripe_read_wall,
                                "block_latency": stripe_write_wall + stripe_read_wall,
                            })

                elif raid_type == "RAID 6":
                    data_per_stripe = num_disks - 2
                    for s_start in range(0, len(batch_bytes), data_per_stripe):
                        sub_bytes = batch_bytes[s_start: s_start + data_per_stripe]
                        sub_meta = batch_meta[s_start: s_start + data_per_stripe]
                        k = len(sub_bytes)

                        p_disk = stripe_idx % num_disks
                        q_disk = (stripe_idx + 1) % num_disks
                        data_disks = [d for d in range(num_disks) if d not in (p_disk, q_disk)]
                        stripe_idx += 1

                        p_bytes = compute_xor_parity(sub_bytes)
                        q_bytes = compute_q_parity(sub_bytes)

                        data_locs = []
                        for i, data in enumerate(sub_bytes):
                            d_id = data_disks[i]
                            off = disks.allocate_write(d_id, len(data))
                            data_locs.append((d_id, off, len(data)))
                        p_off = disks.allocate_write(p_disk, len(p_bytes))
                        q_off = disks.allocate_write(q_disk, len(q_bytes))

                        t_w0 = time.perf_counter()
                        w_futures = [
                            executor.submit(
                                disks.write_at, data_locs[i][0], data_locs[i][1], sub_bytes[i], service_time_ms
                            )
                            for i in range(k)
                        ]
                        w_futures.append(executor.submit(disks.write_at, p_disk, p_off, p_bytes, service_time_ms))
                        w_futures.append(executor.submit(disks.write_at, q_disk, q_off, q_bytes, service_time_ms))
                        for fut in w_futures:
                            fut.result()
                        stripe_write_wall = time.perf_counter() - t_w0
                        total_write_time += stripe_write_wall
                        actual_writes += k + 2

                        t_r0 = time.perf_counter()
                        r_futures = [
                            executor.submit(disks.read_at, d_id, off, orig_len, service_time_ms)
                            for (d_id, off, orig_len) in data_locs
                        ]
                        read_results = [fut.result() for fut in r_futures]
                        stripe_read_wall = time.perf_counter() - t_r0
                        total_read_time += stripe_read_wall
                        actual_reads += k

                        read_back = [res[0] for res in read_results]
                        if read_back != sub_bytes:
                            raise RuntimeError("RAID 6 data verification failed!")

                        for meta in sub_meta:
                            block_records.append({
                                "rows": meta[2],
                                "is_full_block": meta[3],
                                "write_time": stripe_write_wall,
                                "read_time": stripe_read_wall,
                                "block_latency": stripe_write_wall + stripe_read_wall,
                            })

                elif raid_type == "RAID 10":
                    num_pairs = num_disks // 2
                    for round_start in range(0, len(batch_bytes), num_pairs):
                        sub_bytes = batch_bytes[round_start: round_start + num_pairs]
                        sub_meta = batch_meta[round_start: round_start + num_pairs]
                        pair_locations = []

                        t_w0 = time.perf_counter()
                        future_pairs = []
                        for i, data in enumerate(sub_bytes):
                            global_idx = batch_start + round_start + i
                            pair_idx = global_idx % num_pairs
                            d1, d2 = 2 * pair_idx, 2 * pair_idx + 1
                            off1 = disks.allocate_write(d1, len(data))
                            off2 = disks.allocate_write(d2, len(data))
                            pair_locations.append((d1, off1, len(data)))
                            f1 = executor.submit(disks.write_at, d1, off1, data, service_time_ms)
                            f2 = executor.submit(disks.write_at, d2, off2, data, service_time_ms)
                            future_pairs.append((f1, f2))

                        w_times = [max(f1.result(), f2.result()) for f1, f2 in future_pairs]
                        total_write_time += time.perf_counter() - t_w0
                        actual_writes += 2 * len(sub_bytes)

                        t_r0 = time.perf_counter()
                        read_futures = [
                            executor.submit(disks.read_at, d1, off1, orig_len, service_time_ms)
                            for (d1, off1, orig_len) in pair_locations
                        ]
                        read_results = [fut.result() for fut in read_futures]
                        total_read_time += time.perf_counter() - t_r0
                        actual_reads += len(sub_bytes)

                        read_back = [res[0] for res in read_results]
                        r_times = [res[1] for res in read_results]
                        if read_back != sub_bytes:
                            raise RuntimeError("RAID 10 data verification failed!")

                        for i, meta in enumerate(sub_meta):
                            block_records.append({
                                "rows": meta[2],
                                "is_full_block": meta[3],
                                "write_time": w_times[i],
                                "read_time": r_times[i],
                                "block_latency": w_times[i] + r_times[i],
                            })

                else:
                    raise ValueError(f"Unsupported RAID type: {raid_type}")

                if progress_cb:
                    done = min(batch_start + len(batch_bytes), total_blocks)
                    progress_cb(done, total_blocks)

        total_access_time = total_read_time + total_write_time
        total_iops = (actual_reads + actual_writes) / total_access_time if total_access_time > 0 else 0.0
        avg_throughput_mbps = (
            (total_data_bytes / (1024.0 * 1024.0)) / total_access_time if total_access_time > 0 else 0.0
        )

        df = pd.DataFrame(block_records)
        full_df = df[df["is_full_block"]]
        partial_df = df[~df["is_full_block"]]

        full_count = len(full_df)
        avg_block_latency = float(full_df["block_latency"].mean()) if full_count > 0 else None
        var_block_latency = (
            float(full_df["block_latency"].var(ddof=1)) if full_count > 1 else (0.0 if full_count == 1 else None)
        )

        partial_info = "None"
        if not partial_df.empty:
            p_row = partial_df.iloc[0]
            partial_info = f"{int(p_row['rows']):,} rows | {p_row['block_latency']:.5f}s (excluded)"

        return {
            "raid_type": raid_type,
            "num_disks": num_disks,
            "read_time": total_read_time,
            "write_time": total_write_time,
            "total_iops": total_iops,
            "avg_throughput_mbps": avg_throughput_mbps,
            "total_access_time": total_access_time,
            "full_blocks": full_count,
            "avg_block_latency": avg_block_latency,
            "var_block_latency": var_block_latency,
            "partial_info": partial_info,
            "actual_reads": actual_reads,
            "actual_writes": actual_writes,
        }
    finally:
        disks.close_and_cleanup()


def strip_data_to_disks(
    data_blocks: list[bytes],
    num_disks: int,
    strip_size_kb: int = 64,
) -> dict:
    """
    Distribute data blocks across `num_disks` in round-robin stripes (RAID 0 mapping).

    If any block exceeds `strip_size_kb * 1024` bytes, it is split into strip-sized chunks;
    otherwise each block is treated as one strip unit.
    """
    if isinstance(num_disks, bool) or not isinstance(num_disks, int) or num_disks < 1:
        raise ValueError(f"num_disks must be a positive integer, got {num_disks!r}.")
    if strip_size_kb <= 0:
        raise ValueError(f"strip_size_kb must be > 0, got {strip_size_kb}.")
    if not data_blocks:
        raise ValueError("data_blocks cannot be empty.")

    strip_bytes = strip_size_kb * 1024
    normalized_blocks: list[bytes] = []
    for blk in data_blocks:
        raw = blk.encode("utf-8") if isinstance(blk, str) else bytes(blk)
        if len(raw) <= strip_bytes:
            normalized_blocks.append(raw)
        else:
            for pos in range(0, len(raw), strip_bytes):
                normalized_blocks.append(raw[pos: pos + strip_bytes])

    disk_blocks: dict[int, list[bytes]] = {d: [] for d in range(num_disks)}
    block_assignments: list[tuple[int, int, bytes]] = []
    for idx, blk in enumerate(normalized_blocks):
        d_id = idx % num_disks
        disk_blocks[d_id].append(blk)
        block_assignments.append((idx, d_id, blk))

    return {
        "num_disks": num_disks,
        "strip_size_kb": strip_size_kb,
        "total_blocks": len(normalized_blocks),
        "disk_blocks": disk_blocks,
        "assignments": block_assignments,
    }


def simulate_write(
    disk_id: int,
    block: bytes,
    service_time_ms: float = 0.0,
    disk_array: Optional[VirtualDiskArray] = None,
    offset: Optional[int] = None,
) -> float:
    """
    Simulate writing a single block to `disk_id` with optional `service_time_ms` latency.
    Returns elapsed write time in seconds.
    """
    if disk_array is not None:
        off = disk_array.allocate_write(disk_id, len(block)) if offset is None else offset
        return disk_array.write_at(disk_id, off, block, service_time_ms=service_time_ms)

    t0 = time.perf_counter()
    if service_time_ms > 0:
        time.sleep(service_time_ms / 1000.0)
    return time.perf_counter() - t0


def run_simulation(
    num_disks: int,
    strip_map: dict,
    service_time_ms: float = 0.0,
    simulate_parity: bool = False,
    keep_disks: bool = False,
    base_path: Optional[str] = None,
) -> dict:
    """
    Execute a threaded disk simulation over a `strip_map` produced by `strip_data_to_disks`.

    When `simulate_parity=True` (RAID 5 mode, requires num_disks >= 3), writes rotating
    XOR parity blocks and returns a `parity_map` suitable for `simulate_rebuild`.
    When `keep_disks=True`, virtual disk files are preserved on disk (and closed) so
    failure & rebuild can operate on real files; call `cleanup_parity_map` afterward.
    """
    if not strip_map or not strip_map.get("assignments"):
        raise ValueError("strip_map is empty or invalid.")

    raid_type = "RAID 5" if simulate_parity else "RAID 0"
    _validate_raid_disk_count(raid_type, num_disks)

    all_blocks = [item[2] for item in strip_map["assignments"]]
    disks = create_virtual_disks(num_disks, base_path=base_path)
    total_write_time = 0.0
    total_read_time = 0.0
    actual_writes = 0
    actual_reads = 0
    stripes_meta: list[dict] = []

    try:
        with ThreadPoolExecutor(max_workers=num_disks) as executor:
            if not simulate_parity:
                for start in range(0, len(all_blocks), num_disks):
                    sub = all_blocks[start: start + num_disks]
                    locs = []
                    t_w0 = time.perf_counter()
                    w_futs = []
                    for i, blk in enumerate(sub):
                        d_id = (start + i) % num_disks
                        off = disks.allocate_write(d_id, len(blk))
                        locs.append((d_id, off, len(blk)))
                        w_futs.append(executor.submit(disks.write_at, d_id, off, blk, service_time_ms))
                    for f in w_futs:
                        f.result()
                    total_write_time += time.perf_counter() - t_w0
                    actual_writes += len(sub)

                    t_r0 = time.perf_counter()
                    r_futs = [
                        executor.submit(disks.read_at, d_id, off, length, service_time_ms)
                        for d_id, off, length in locs
                    ]
                    read_back = [f.result()[0] for f in r_futs]
                    total_read_time += time.perf_counter() - t_r0
                    actual_reads += len(sub)
                    if read_back != sub:
                        raise RuntimeError("RAID 0 strip verification failed!")
            else:
                data_per_stripe = num_disks - 1
                stripe_idx = 0
                for start in range(0, len(all_blocks), data_per_stripe):
                    sub = all_blocks[start: start + data_per_stripe]
                    k = len(sub)
                    parity_disk = stripe_idx % num_disks
                    data_disks = [d for d in range(num_disks) if d != parity_disk]

                    parity_bytes = compute_xor_parity(sub)

                    stripe_slots: dict[int, dict] = {}
                    w_futs = []
                    data_locs = []

                    t_w0 = time.perf_counter()
                    for i, blk in enumerate(sub):
                        d_id = data_disks[i]
                        off = disks.allocate_write(d_id, len(blk))
                        data_locs.append((d_id, off, len(blk)))
                        stripe_slots[d_id] = {
                            "role": "data",
                            "offset": off,
                            "length": len(blk),
                            "sha256": hashlib.sha256(blk).hexdigest(),
                        }
                        w_futs.append(executor.submit(disks.write_at, d_id, off, blk, service_time_ms))

                    p_off = disks.allocate_write(parity_disk, len(parity_bytes))
                    stripe_slots[parity_disk] = {
                        "role": "parity",
                        "offset": p_off,
                        "length": len(parity_bytes),
                        "sha256": hashlib.sha256(parity_bytes).hexdigest(),
                    }
                    w_futs.append(executor.submit(disks.write_at, parity_disk, p_off, parity_bytes, service_time_ms))

                    for f in w_futs:
                        f.result()
                    total_write_time += time.perf_counter() - t_w0
                    actual_writes += k + 1

                    t_r0 = time.perf_counter()
                    r_futs = [
                        executor.submit(disks.read_at, d_id, off, length, service_time_ms)
                        for d_id, off, length in data_locs
                    ]
                    read_back = [f.result()[0] for f in r_futs]
                    total_read_time += time.perf_counter() - t_r0
                    actual_reads += k
                    if read_back != sub:
                        raise RuntimeError("RAID 5 strip verification failed!")

                    stripes_meta.append({
                        "stripe_idx": stripe_idx,
                        "parity_disk": parity_disk,
                        "data_disks": data_disks[:k],
                        "slots": stripe_slots,
                    })
                    stripe_idx += 1

        total_time = total_read_time + total_write_time
        iops_effective = (actual_reads + actual_writes) / total_time if total_time > 0 else 0.0

        parity_map = None
        if simulate_parity:
            parity_map = {
                "raid_type": "RAID 5",
                "num_disks": num_disks,
                "temp_dir": disks.temp_dir,
                "disk_paths": list(disks.paths),
                "stripes": stripes_meta,
            }

        if keep_disks and simulate_parity:
            disks.close_files()
        else:
            disks.close_and_cleanup()

        return {
            "raid_type": raid_type,
            "num_disks": num_disks,
            "TotalTime_s": total_time,
            "ReadTime_s": total_read_time,
            "WriteTime_s": total_write_time,
            "IOPS_effective": iops_effective,
            "actual_reads": actual_reads,
            "actual_writes": actual_writes,
            "total_blocks": len(all_blocks),
            "verified": True,
            "parity_map": parity_map,
        }
    except Exception:
        disks.close_and_cleanup()
        raise


def simulate_rebuild(
    failed_disk_id: int,
    parity_map: dict,
    service_time_ms: float = 0.0,
) -> dict:
    """
    Reconstruct a failed RAID 5 virtual disk using XOR parity from surviving disks,
    write the recovered blocks to a replacement virtual disk file, and verify
    every recovered block byte-for-byte (SHA-256) against the original data.
    """
    if not parity_map or parity_map.get("raid_type") != "RAID 5":
        raise ValueError("Rebuild requires a valid RAID 5 parity_map.")

    num_disks = parity_map["num_disks"]
    if num_disks < 3:
        raise ValueError(f"RAID 5 rebuild requires at least 3 disks, got {num_disks}.")
    if isinstance(failed_disk_id, bool) or not isinstance(failed_disk_id, int) or not (0 <= failed_disk_id < num_disks):
        raise ValueError(f"Invalid failed_disk_id {failed_disk_id!r} for {num_disks}-disk array.")

    disk_paths: list[str] = parity_map["disk_paths"]
    stripes: list[dict] = parity_map["stripes"]

    missing_disks = [d for d in range(num_disks) if not os.path.isfile(disk_paths[d])]
    for d in missing_disks:
        if d != failed_disk_id:
            raise RuntimeError(
                f"Cannot rebuild RAID 5: multiple disks missing ({missing_disks}). "
                "RAID 5 tolerates at most 1 disk failure."
            )

    # Open surviving disks read-only and create a fresh replacement file for failed_disk_id
    surviving_handles: dict[int, object] = {}
    rebuilt_path = disk_paths[failed_disk_id]
    reconstructed_blocks = 0
    reconstructed_bytes = 0

    try:
        for d in range(num_disks):
            if d != failed_disk_id:
                if not os.path.isfile(disk_paths[d]):
                    raise FileNotFoundError(f"Surviving disk file missing: {disk_paths[d]}")
                surviving_handles[d] = open(disk_paths[d], "rb")

        t_rebuild_start = time.perf_counter()

        with open(rebuilt_path, "w+b") as target_file:
            for stripe in stripes:
                slots = stripe["slots"]
                if failed_disk_id not in slots:
                    continue

                failed_slot = slots[failed_disk_id]
                surviving_blocks: list[bytes] = []

                for d_id, slot in slots.items():
                    if d_id == failed_disk_id:
                        continue
                    if service_time_ms > 0:
                        time.sleep(service_time_ms / 1000.0)
                    f = surviving_handles[d_id]
                    f.seek(slot["offset"])
                    surviving_blocks.append(f.read(slot["length"]))

                # Reconstruct missing block via XOR of all surviving blocks in this stripe
                raw_reconstructed = compute_xor_parity(surviving_blocks)
                recovered_block = raw_reconstructed[: failed_slot["length"]]

                if service_time_ms > 0:
                    time.sleep(service_time_ms / 1000.0)
                target_file.seek(failed_slot["offset"])
                target_file.write(recovered_block)
                target_file.flush()

                reconstructed_blocks += 1
                reconstructed_bytes += len(recovered_block)

        rebuild_time = time.perf_counter() - t_rebuild_start

        # Byte-for-byte (SHA-256) verification of every reconstructed block on the restored disk
        with open(rebuilt_path, "rb") as verify_file:
            for stripe in stripes:
                slots = stripe["slots"]
                if failed_disk_id not in slots:
                    continue
                failed_slot = slots[failed_disk_id]
                verify_file.seek(failed_slot["offset"])
                actual_data = verify_file.read(failed_slot["length"])
                actual_hash = hashlib.sha256(actual_data).hexdigest()
                if actual_hash != failed_slot["sha256"]:
                    raise RuntimeError(
                        f"Rebuild verification failed at stripe {stripe['stripe_idx']} on disk {failed_disk_id}!"
                    )

        return {
            "failed_disk_id": failed_disk_id,
            "rebuild_time": rebuild_time,
            "verified": True,
            "reconstructed_blocks": reconstructed_blocks,
            "reconstructed_bytes": reconstructed_bytes,
            "status": f"Disk {failed_disk_id} rebuilt & verified ({reconstructed_blocks} blocks)",
        }
    finally:
        for f in surviving_handles.values():
            try:
                f.close()
            except OSError:
                pass


def cleanup_parity_map(parity_map: Optional[dict]) -> None:
    """Delete the temporary virtual disk directory referenced by a parity_map."""
    if parity_map and parity_map.get("temp_dir"):
        shutil.rmtree(parity_map["temp_dir"], ignore_errors=True)


def run_file_level_simulation(
    raid_type: str,
    file_paths: list[str],
    num_disks: int = 4,
    strip_size_kb: int = 64,
    service_time_ms: float = 0.0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """
    File-level RAID simulation using streaming staging.
    Reads input files in bounded chunks instead of storing
    all file contents in RAM.
    """
    _validate_raid_disk_count(raid_type, num_disks)

    if not file_paths:
        raise ValueError("No files provided for file-level simulation.")

    if strip_size_kb <= 0:
        raise ValueError(
            f"strip_size_kb must be > 0, got {strip_size_kb}."
        )

    chunk_bytes = strip_size_kb * 1024
    total_data_bytes = 0
    block_index: list[tuple[int, int, int, bool]] = []
    offset = 0

    # Use temporary disk storage instead of retaining file data in RAM.
    with tempfile.TemporaryFile(mode="w+b") as staging_file:

        for path in file_paths:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"File not found: {path}")

            with open(path, "rb") as source_file:
                while True:
                    data = source_file.read(chunk_bytes)

                    if not data:
                        break

                    length = len(data)

                    staging_file.write(data)

                    block_index.append(
                        (
                            offset,
                            length,
                            length,
                            length == chunk_bytes
                        )
                    )

                    offset += length
                    total_data_bytes += length

        if not block_index:
            raise ValueError(
                "All selected files are empty (0 bytes)."
            )

        staging_file.flush()
        staging_file.seek(0)

        res = run_raid_simulation(
            raid_type=raid_type,
            staging_file=staging_file,
            block_index=block_index,
            progress_cb=progress_cb,
            num_disks=num_disks,
            service_time_ms=service_time_ms,
        )

        res["simulation_mode"] = "File-Level"
        res["files_processed"] = len(file_paths)
        res["total_data_bytes"] = total_data_bytes

        return res
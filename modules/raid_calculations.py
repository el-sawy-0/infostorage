"""
Theoretical RAID storage performance and capacity calculations.

All ratio parameters (`read_ratio`, `write_ratio`) are expressed as fractions
in the range [0.0, 1.0] such that `read_ratio + write_ratio == 1.0`.
"""

from __future__ import annotations

import math
from typing import Union

RaidLevelInput = Union[str, int]

_SUPPORTED_RAID_LEVELS = {"RAID 0": 0, "RAID 1": 1, "RAID 5": 5, "RAID 6": 6, "RAID 10": 10}
_WRITE_PENALTIES = {
    "RAID 0": 1,
    "RAID 1": 2,
    "RAID 5": 4,
    "RAID 6": 6,
    "RAID 10": 2,
}
_MIN_DISKS = {
    "RAID 0": 2,
    "RAID 1": 2,
    "RAID 5": 3,
    "RAID 6": 4,
    "RAID 10": 4,
}


def normalize_raid_level(raid_level: RaidLevelInput) -> str:
    """
    Normalize a RAID level identifier to canonical form
    ('RAID 0', 'RAID 1', 'RAID 5', 'RAID 6', 'RAID 10').

    Raises:
        ValueError: If the RAID level is not supported.
    """
    if isinstance(raid_level, bool):
        raise ValueError(f"Unsupported RAID level: {raid_level!r}")
    if isinstance(raid_level, int):
        key = f"RAID {raid_level}"
    elif isinstance(raid_level, str):
        cleaned = raid_level.strip().upper().replace("_", " ").replace("-", " ")
        if cleaned in ("0", "1", "5", "6", "10"):
            key = f"RAID {cleaned}"
        elif cleaned in ("RAID0", "RAID1", "RAID5", "RAID6", "RAID10"):
            key = f"RAID {cleaned[4:]}"
        else:
            key = " ".join(cleaned.split())
    else:
        raise ValueError(f"Unsupported RAID level type: {type(raid_level).__name__}")

    if key not in _SUPPORTED_RAID_LEVELS:
        raise ValueError(
            f"Unsupported RAID level: {raid_level!r}. "
            "Supported levels: RAID 0, RAID 1, RAID 5, RAID 6, RAID 10."
        )
    return key


def _validate_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value}.")
    return float(value)


def _validate_non_negative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}.")
    return float(value)


def rotational_latency_ms(rpm: float) -> float:
    """
    Calculate average rotational latency in milliseconds.

    Formula:
        rotational_latency_ms = (60 / (2 * rpm)) * 1000

    Args:
        rpm: Disk rotational speed in revolutions per minute (> 0).

    Returns:
        Average rotational latency in milliseconds.
    """
    rpm_val = _validate_positive(rpm, "rpm")
    return (60.0 / (2.0 * rpm_val)) * 1000.0


def transfer_time_ms(io_size_bytes: float, transfer_rate_MBps: float) -> float:
    """
    Calculate data transfer time in milliseconds using binary MiB/s (1024 * 1024).

    Formula:
        transfer_time_ms = (io_size_bytes / (transfer_rate_MBps * 1024 * 1024)) * 1000

    Args:
        io_size_bytes: I/O request size in bytes (>= 0).
        transfer_rate_MBps: Sustained disk transfer rate in MB/s (> 0).

    Returns:
        Transfer time in milliseconds.
    """
    size_val = _validate_non_negative(io_size_bytes, "io_size_bytes")
    rate_val = _validate_positive(transfer_rate_MBps, "transfer_rate_MBps")
    return (size_val / (rate_val * 1024.0 * 1024.0)) * 1000.0


def service_time_ms(
    seek_ms: float,
    rpm: float,
    io_size_bytes: float,
    transfer_rate_MBps: float,
) -> float:
    """
    Calculate total disk service time in milliseconds for a single I/O operation.

    Formula:
        service_time_ms = seek_ms + rotational_latency_ms(rpm) + transfer_time_ms(io_size_bytes, transfer_rate_MBps)

    Args:
        seek_ms: Average seek time in milliseconds (>= 0).
        rpm: Disk rotational speed in RPM (> 0).
        io_size_bytes: I/O request size in bytes (>= 0).
        transfer_rate_MBps: Sustained disk transfer rate in MB/s (> 0).

    Returns:
        Service time in milliseconds.
    """
    seek_val = _validate_non_negative(seek_ms, "seek_ms")
    rot_val = rotational_latency_ms(rpm)
    xfer_val = transfer_time_ms(io_size_bytes, transfer_rate_MBps)
    return seek_val + rot_val + xfer_val


def iops_from_service_time(service_time_ms: float) -> float:
    """
    Calculate single-disk theoretical IOPS from service time in milliseconds.

    Formula:
        iops = 1000 / service_time_ms

    Args:
        service_time_ms: Service time in milliseconds (> 0).

    Returns:
        Theoretical IOPS per disk.
    """
    st = _validate_positive(service_time_ms, "service_time_ms")
    return 1000.0 / st


def write_penalty(raid_level: RaidLevelInput) -> int:
    """
    Return the write penalty (physical disk I/Os per logical write) for a RAID level.

    Model:
        - RAID 0: 1 (direct stripe write, no redundancy overhead)
        - RAID 1: 2 (mirrored write to 2 disks)
        - RAID 5: 4 (read-modify-write: read old data, read old parity, write new data, write new parity)

    Args:
        raid_level: RAID level ('RAID 0', 'RAID 1', 'RAID 5', or 0/1/5).

    Returns:
        Integer write penalty.
    """
    canonical = normalize_raid_level(raid_level)
    return _WRITE_PENALTIES[canonical]


def disk_load(
    total_iops: float,
    read_ratio: float,
    write_ratio: float,
    raid_level: RaidLevelInput,
) -> float:
    """
    Calculate total physical disk IOPS load accounting for RAID write penalty.

    Note:
        `read_ratio` and `write_ratio` are fractions in [0.0, 1.0] (not percentages),
        and must satisfy `read_ratio + write_ratio == 1.0`.

    Formula:
        disk_load = total_iops * read_ratio + total_iops * write_ratio * write_penalty(raid_level)

    Args:
        total_iops: Host-level IOPS demand (>= 0).
        read_ratio: Fraction of read operations in [0.0, 1.0].
        write_ratio: Fraction of write operations in [0.0, 1.0].
        raid_level: RAID level ('RAID 0', 'RAID 1', 'RAID 5', or 0/1/5).

    Returns:
        Total backend disk IOPS load.
    """
    iops_val = _validate_non_negative(total_iops, "total_iops")
    r_val = _validate_non_negative(read_ratio, "read_ratio")
    w_val = _validate_non_negative(write_ratio, "write_ratio")
    if r_val > 1.0 or w_val > 1.0:
        raise ValueError(
            f"read_ratio ({r_val}) and write_ratio ({w_val}) must be fractions in [0.0, 1.0]."
        )
    if abs((r_val + w_val) - 1.0) > 1e-6:
        raise ValueError(
            f"read_ratio + write_ratio must equal 1.0, got {r_val} + {w_val} = {r_val + w_val}."
        )
    penalty = write_penalty(raid_level)
    return iops_val * r_val + iops_val * w_val * penalty


def usable_capacity_gb(
    num_disks: int,
    disk_size_gb: float,
    raid_level: RaidLevelInput,
) -> float:
    """
    Calculate usable array capacity in GB for a given RAID level.

    Formulas & Minimum Disk Requirements:
        - RAID 0 (min 2 disks): num_disks * disk_size_gb
        - RAID 1 (min 2 disks, even count for mirrored pairs): (num_disks // 2) * disk_size_gb
        - RAID 5 (min 3 disks): (num_disks - 1) * disk_size_gb

    Args:
        num_disks: Number of physical disks in the array.
        disk_size_gb: Capacity of each disk in GB (> 0).
        raid_level: RAID level ('RAID 0', 'RAID 1', 'RAID 5', or 0/1/5).

    Returns:
        Usable capacity in GB.
    """
    if isinstance(num_disks, bool) or not isinstance(num_disks, int):
        raise ValueError(f"num_disks must be an integer, got {num_disks!r}.")
    size_val = _validate_positive(disk_size_gb, "disk_size_gb")
    canonical = normalize_raid_level(raid_level)
    min_req = _MIN_DISKS[canonical]
    if num_disks < min_req:
        raise ValueError(f"{canonical} requires at least {min_req} disks, got {num_disks}.")

    if canonical == "RAID 0":
        return float(num_disks) * size_val
    if canonical in ("RAID 1", "RAID 10"):
        if num_disks % 2 != 0:
            raise ValueError(
                f"{canonical} mirrored pairs require an even number of disks (>= {min_req}), got {num_disks}."
            )
        return float(num_disks // 2) * size_val
    if canonical == "RAID 6":
        return float(num_disks - 2) * size_val
    # RAID 5
    return float(num_disks - 1) * size_val


def disks_for_capacity(required_gb: float, disk_size_gb: float) -> int:
    """
    Calculate the minimum number of raw data disks required to satisfy a capacity requirement.

    Formula:
        ceil(required_gb / disk_size_gb)

    Args:
        required_gb: Required usable capacity in GB (>= 0).
        disk_size_gb: Capacity per disk in GB (> 0).

    Returns:
        Minimum integer number of disks.
    """
    req_val = _validate_non_negative(required_gb, "required_gb")
    size_val = _validate_positive(disk_size_gb, "disk_size_gb")
    if req_val == 0:
        return 0
    return int(math.ceil(req_val / size_val))


def disks_for_performance(required_iops: float, iops_per_disk: float) -> int:
    """
    Calculate the minimum number of disks required to satisfy an IOPS performance requirement.

    Formula:
        ceil(required_iops / iops_per_disk)

    Args:
        required_iops: Required total disk IOPS load (>= 0).
        iops_per_disk: Sustainable IOPS of a single disk (> 0).

    Returns:
        Minimum integer number of disks.
    """
    req_val = _validate_non_negative(required_iops, "required_iops")
    per_disk_val = _validate_positive(iops_per_disk, "iops_per_disk")
    if req_val == 0:
        return 0
    return int(math.ceil(req_val / per_disk_val))

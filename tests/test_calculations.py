"""Unit and acceptance tests for raid_calculations.py."""

import math
import pytest

from modules.raid_calculations import (
    disk_load,
    disks_for_capacity,
    disks_for_performance,
    iops_from_service_time,
    rotational_latency_ms,
    service_time_ms,
    transfer_time_ms,
    usable_capacity_gb,
    write_penalty,
)


def test_scenario_a_calculation_sanity():
    """Acceptance Test 1: Verify Scenario A theoretical values."""
    rot = rotational_latency_ms(15000)
    assert math.isclose(rot, 2.0, rel_tol=1e-6)

    # Assuming 4 KB (4096 bytes) I/O block size
    xfer = transfer_time_ms(4096, 40)
    svc = service_time_ms(5, 15000, 4096, 40)
    assert math.isclose(svc, 5.0 + 2.0 + xfer, rel_tol=1e-6)
    assert 7.0 <= svc <= 7.2

    iops = iops_from_service_time(svc)
    assert 139.0 <= iops <= 142.0

    load = disk_load(1200, 0.67, 0.33, "RAID 5")
    assert math.isclose(load, 2388.0, rel_tol=1e-6)

    cap = usable_capacity_gb(4, 200, "RAID 5")
    assert math.isclose(cap, 600.0, rel_tol=1e-6)


def test_write_penalties_and_capacities():
    assert write_penalty("RAID 0") == 1
    assert write_penalty("RAID 1") == 2
    assert write_penalty("RAID 5") == 4
    assert write_penalty(5) == 4
    assert write_penalty("RAID 6") == 6
    assert write_penalty("RAID 10") == 2

    assert usable_capacity_gb(4, 200, "RAID 0") == 800.0
    assert usable_capacity_gb(4, 200, "RAID 1") == 400.0
    assert usable_capacity_gb(3, 200, "RAID 5") == 400.0
    assert usable_capacity_gb(4, 200, "RAID 6") == 400.0
    assert usable_capacity_gb(4, 200, "RAID 10") == 400.0


def test_disks_for_capacity_and_performance():
    assert disks_for_capacity(600, 200) == 3
    assert disks_for_capacity(601, 200) == 4
    assert disks_for_capacity(0, 200) == 0

    assert disks_for_performance(2388, 140) == 18
    assert disks_for_performance(0, 140) == 0


@pytest.mark.parametrize(
    "fn,args",
    [
        (rotational_latency_ms, (0,)),
        (rotational_latency_ms, (-7200,)),
        (transfer_time_ms, (-10, 40)),
        (transfer_time_ms, (4096, 0)),
        (service_time_ms, (-1, 15000, 4096, 40)),
        (iops_from_service_time, (0,)),
        (write_penalty, ("RAID 99",)),
        (usable_capacity_gb, (3, 200, "RAID 6")),
        (usable_capacity_gb, (2, 200, "RAID 10")),
        (usable_capacity_gb, (5, 200, "RAID 10")),
        (disk_load, (1000, 0.5, 0.4, "RAID 5")),
        (disk_load, (1000, 67, 33, "RAID 5")),
        (usable_capacity_gb, (2, 200, "RAID 5")),
        (usable_capacity_gb, (3, 200, "RAID 1")),
        (usable_capacity_gb, (1, 200, "RAID 0")),
        (usable_capacity_gb, (4, -200, "RAID 5")),
        (disks_for_capacity, (-10, 200)),
        (disks_for_performance, (100, 0)),
    ],
)
def test_invalid_inputs_raise_value_error(fn, args):
    with pytest.raises(ValueError):
        fn(*args)

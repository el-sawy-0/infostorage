"""Per-browser state and presentation adapters for the original RAID modules."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
import math
from pathlib import Path
import tempfile
import threading
from uuid import uuid4

import pandas as pd

from modules import raid_calculations as calc
from modules import reporting, simulation_worker as worker
from modules.data_analysis import append_run, create_empty_report_df

ROOT = Path(__file__).resolve().parents[1]
LEVELS = list(calc._MIN_DISKS)
DEFAULTS = (4, 200, "RAID 5", 15000, 5, 40, 1200, 67, 64, 4096)


def integer(value, label, minimum=1):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum or int(value) != value):
        raise ValueError(f"{label} must be a whole number of at least {minimum}.")
    return int(value)


def configuration(disks, capacity, level, rpm, seek, rate, iops, read, strip, size):
    if any(v is None for v in (capacity, rpm, seek, rate, iops, read)):
        raise ValueError("Fill in every configuration field before applying changes.")
    if not 0 <= read <= 100:
        raise ValueError("Read percentage must be between 0 and 100.")
    return dict(
        num_disks=integer(disks, "Disk count", 2), disk_size_gb=capacity,
        rpm=rpm, seek_ms=seek, transfer_rate_MBps=rate,
        raid_level=calc.normalize_raid_level(level), total_iops=iops,
        read_ratio=read / 100, write_ratio=1 - read / 100,
        strip_size_kb=integer(strip, "Strip size"),
        io_size_bytes=integer(size, "I/O size", 0), sim_mode="Block-Level",
    )


def metrics(cfg):
    """Validate and calculate before committing any new configuration."""
    n = cfg["num_disks"]
    size = cfg["disk_size_gb"]
    level = cfg["raid_level"]

    rpm = cfg["rpm"]
    io = cfg["io_size_bytes"]
    rate = cfg["transfer_rate_MBps"]

    usable = calc.usable_capacity_gb(n, size, level)

    service = calc.service_time_ms(
        cfg["seek_ms"], rpm, io, rate
    )

    iops = calc.iops_from_service_time(service)

    load = calc.disk_load(
        cfg["total_iops"],
        cfg["read_ratio"],
        cfg["write_ratio"],
        level
    )

    minimum = calc._MIN_DISKS[level]

    # Find the minimum valid disk count for this RAID level.
    def valid_disk_count(required):
        disks = max(minimum, required)

        # RAID 1 and RAID 10 require an even disk count.
        if level in ("RAID 1", "RAID 10") and disks % 2 != 0:
            disks += 1

        return disks

    # Calculate disks required for usable capacity.
    step = 2 if level in ("RAID 1", "RAID 10") else 1

    by_capacity = minimum

    while calc.usable_capacity_gb(by_capacity, size, level) < usable:
        by_capacity += step

    # Calculate disks required for performance.
    raw_performance_disks = calc.disks_for_performance(
        load, iops
    )

    by_performance = valid_disk_count(raw_performance_disks)

    return dict(
        raw=n * size,
        usable=usable,
        redundancy=n * size - usable,
        efficiency=100 * usable / (n * size),

        minimum=minimum,
        penalty=calc.write_penalty(level),
        rotation=calc.rotational_latency_ms(rpm),
        transfer=calc.transfer_time_ms(io, rate),

        service=service,
        iops=iops,
        load=load,

        capacity_disks=by_capacity,
        performance_disks=by_performance,

        recommended=max(by_capacity, by_performance),
    )



def read_dataset(path):
    """Count all records in bounded chunks, retaining only the first 100."""
    if not path.is_file():
        raise ValueError(f"Upload {path.name} again. The file is unavailable.")
    if not path.stat().st_size:
        raise ValueError(f"{path.name} is empty (0 bytes).")
    options = {"sep": None, "engine": "python"} if path.suffix.lower() == ".txt" else {}
    for encoding in ("utf-8-sig", "latin-1"):
        count, preview = 0, None
        try:
            with pd.read_csv(path, chunksize=50000, encoding=encoding, **options) as reader:
                for frame in reader:
                    if preview is None:
                        preview = frame.head(100).copy()
                    count += len(frame)
            if count == 0:
                raise ValueError("Include a header and at least one data row.")
            return count, preview
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise ValueError(f"Cannot parse {path.name}. {exc}") from exc
    raise ValueError(f"Unable to decode {path.name} as UTF-8 or Latin-1.")


@dataclass
class Dataset:
    paths: list[str] = field(default_factory=list)
    rows: int = 0
    size: int = 0

    def describe(self):
        if not self.paths:
            return "No dataset loaded"
        name = Path(self.paths[0]).name if len(self.paths) == 1 else f"{len(self.paths)} files"
        return f"{name} · {self.rows:,} rows · {self.size:,} bytes"


@dataclass
class Session:
    """Gradio deep-copies a pristine instance on first use in each session."""

    cfg: dict = field(default_factory=lambda: configuration(*DEFAULTS))
    dataset: Dataset = field(default_factory=Dataset)
    history: pd.DataFrame = field(default_factory=create_empty_report_df)
    scaling: list[dict] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    parity: dict | None = None
    performance: str | None = None
    report_root: Path = ROOT / "reports"
    _preview: tempfile.TemporaryDirectory | None = None

    @cached_property
    def lock(self):
        return threading.Lock()

    @contextmanager
    def operation(self):
        if not self.lock.acquire(blocking=False):
            raise ValueError("An operation is running in this session. Wait for it to finish.")
        try:
            yield
        finally:
            self.lock.release()

    def close(self):
        with self.lock:
            worker.cleanup_parity_map(self.parity)
            self.parity = None
            if self._preview:
                self._preview.cleanup()
                self._preview = None

    def reset(self):
        worker.cleanup_parity_map(self.parity)
        self.parity = self.performance = None
        self.history = create_empty_report_df()
        self.scaling.clear()
        self.logs.append("[Session] Cleared results and recovery state.")

    def apply(self, *values):
        cfg = configuration(*values)
        result = metrics(cfg)
        cfg["sim_mode"] = self.cfg["sim_mode"]
        if "chunk_rows" in self.cfg:
            cfg["chunk_rows"] = self.cfg["chunk_rows"]
        self.cfg = cfg
        self.logs.append(
            f"[Calculation] {cfg['raid_level']} · {cfg['num_disks']} disks · "
            f"{result['service']:.4f} ms · {result['iops']:.2f} IOPS/disk · "
            f"{result['load']:.2f} IOPS load · {result['usable']:g} GB usable"
        )
        return result

    def load(self, paths, folder=False):
        files = [Path(p) for p in paths or []]
        if folder:
            files = sorted((p for p in files if p.suffix.lower() in {".csv", ".txt"}),
                           key=lambda p: p.name.casefold())
        if not files or any(p.suffix.lower() not in {".csv", ".txt"} for p in files):
            raise ValueError("Select one or more CSV or TXT datasets.")
        data = Dataset(paths=list(map(str, files)))
        for i, path in enumerate(files):
            count, sample = read_dataset(path)
            data.rows += count
            data.size += path.stat().st_size
            if i == 0:
                preview = sample
        self.dataset = data
        self.logs.append(f"[Data] {data.describe()}")
        return preview

    def output(self, kind):
        return self.report_root / f"{kind}-{uuid4().hex}"

    def charts(self):
        if self._preview is None:
            self._preview = tempfile.TemporaryDirectory(prefix="raid_graphs_")
        return reporting.export_graphs(self._preview.name, self.history, self.cfg, self.points())

    def points(self):
        # Keep the original row scale unless a raw file input has no row count.
        use_mb = any(p["rows"] is None for p in self.scaling)
        return [dict(dataset_size=p["mb" if use_mb else "rows"], raid_type=p["level"],
                     total_time_s=p["time"]) for p in self.scaling]

    def simulate(self, mode, levels, chunk, source="Loaded dataset", files=None, folder=None):
        """Stream worker events. Only verified results enter the history."""
        cfg = dict(self.cfg, sim_mode=mode)
        paths, rows = self.dataset.paths, self.dataset.rows
        if mode == "Block-Level":
            cfg["chunk_rows"] = integer(chunk, "Rows per block")
        else:
            cfg["strip_size_kb"] = integer(chunk, "Strip size")
            if source != "Loaded dataset":
                paths, rows = (files if source == "Files" else folder), None
                if not paths:
                    raise ValueError("Upload files or a folder for the selected source.")
        if not paths:
            raise ValueError("Load a dataset on the Data tab or use the Dashboard sample first.")
        size_mb = sum(Path(p).stat().st_size for p in paths) / (1024 ** 2)
        results = []
        for event in worker.benchmark_events(paths, levels or [], cfg, rows):
            if event[0] == "log":
                self.logs.append(f"[{mode}] {event[1]}")
            elif event[0] == "result_row":
                r = event[1]
                row = worker.report_row(r)
                if rows is None:
                    row["Dataset Size"] = size_mb
                self.history = append_run(self.history, row)
                self.scaling.append(dict(rows=r["dataset_rows"], mb=size_mb,
                                         level=r["raid_type"], time=r["total_access_time"]))
                self.cfg = cfg
                results.append(r)
                self.logs.append(
                    f"[Verified] {r['raid_type']} · {r['total_data_bytes']:,} bytes · "
                    f"{r['total_access_time']:.6f} s · {r['total_iops']:.2f} IOPS"
                )
            yield event
        self.performance = reporting.save_performance(self.output("run"), results)
        self.logs.append("[Export] Saved raid_performance.csv for this run.")

    def failure(self, disk):
        failed = worker.fail_raid5(self.cfg["num_disks"], self.cfg["strip_size_kb"],
                                   integer(disk, "Disk index", 0))
        worker.cleanup_parity_map(self.parity)
        self.parity = failed
        message = f"RAID 5 disk {disk} removed from the test array. Select Rebuild to recover it."
        self.logs.append(f"[Failure] {message}")
        return message

    def recover(self, missing=None):
        if missing is None:
            result = worker.rebuild_raid5(self.parity)
            self.parity = None
            # Keep the rebuild timing on a RAID 5 row when comparing multiple levels.
            matches = self.history.index[self.history["RAID Type"] == "RAID 5"]
            if len(matches):
                self.history.loc[matches[-1], "Rebuild Time"] = round(result["rebuild_time"], 6)
        else:
            result = worker.recover_raid6(self.cfg["num_disks"], int(missing))
        message = (f"{result['status']} · {result['reconstructed_bytes']:,} bytes · "
                   f"{result['rebuild_time']:.6f} s")
        self.logs.append(f"[Recovery] {message}")
        return message

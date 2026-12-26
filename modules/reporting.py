"""Export a snapshot into a caller-owned directory, one directory per download set."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from modules.data_analysis import save_report_csv, summary_statistics
from modules.visualization import (
    plot_capacity_breakdown,
    plot_raid_comparison,
    plot_time_vs_size,
)

# Matplotlib uses process-wide state. Only rendering needs to be serialized.
_PLOT_LOCK = Lock()


def _output(directory: str | Path, name: str) -> Path:
    folder = Path(directory).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def save_log(directory: str | Path, content: str) -> str:
    if not content.strip():
        raise ValueError("There are no log entries to save yet.")
    path = _output(directory, "simulation_log.txt")
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return str(path)


def save_config(directory: str | Path, cfg: dict) -> str:
    path = _output(directory, "config.json")
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return str(path)


def save_performance(directory: str | Path, results: list[dict]) -> str:
    """Save only the latest batch in the original four-column log format."""
    if not results:
        raise ValueError("Run a simulation first to create the performance log.")
    rows = [
        {
            "RAID Type": result["raid_type"],
            "Read Time": round(result["read_time"], 6),
            "Write Time": round(result["write_time"], 6),
            "Total IOPS": round(result["total_iops"], 2),
        }
        for result in results
    ]
    path = _output(directory, "raid_performance.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def export_csv(directory: str | Path, df: pd.DataFrame) -> str:
    if df.empty:
        raise ValueError("Run a simulation first before exporting the report.")
    return save_report_csv(df, str(_output(directory, "RAID_Report.csv")))


def _write_summary(directory: str | Path, df: pd.DataFrame, cfg: dict) -> str:
    stats = summary_statistics(df)
    lines = [
        "RAID Storage Benchmark Simulator — Summary Report",
        "=" * 52,
        f"Total Recorded Runs: {stats['count']}",
        f"Configuration: {cfg['num_disks']} disks x {cfg['disk_size_gb']} GB, {cfg['rpm']} RPM, "
        f"Seek={cfg['seek_ms']} ms, Transfer={cfg['transfer_rate_MBps']} MB/s",
        "",
        "Overall Metric Statistics:",
    ]
    for metric, vals in stats["metrics"].items():
        lines.append(
            f"  - {metric}: mean={vals['mean']:.4f}, std={vals['std']:.4f}, "
            f"median={vals['median']:.4f}, min={vals['min']:.4f}, max={vals['max']:.4f}"
        )
    lines.extend(["", "Per-RAID Breakdown:"])
    for raid, metrics in stats["by_raid"].items():
        lines.append(f"  [{raid}]")
        for metric, vals in metrics.items():
            lines.append(
                f"    {metric}: mean={vals['mean']:.4f}, std={vals['std']:.4f}, median={vals['median']:.4f}"
            )
    path = _output(directory, "Summary.txt")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def export_graphs(
    directory: str | Path,
    df: pd.DataFrame,
    cfg: dict,
    scaling: list[dict] | None = None,
) -> list[str]:
    """Return the same PNGs for browser previews and report downloads."""
    comparison = str(_output(directory, "raid_comparison.png"))
    capacity = str(_output(directory, "capacity_breakdown.png"))
    timing = str(_output(directory, "time_vs_size.png"))
    if scaling is None:
        scaling = df.to_dict(orient="records")
    with _PLOT_LOCK:
        plot_raid_comparison(df, metric="TotalTime_s", save_path=comparison)
        plot_capacity_breakdown(cfg["num_disks"], cfg["disk_size_gb"], cfg["raid_level"], save_path=capacity)
        plot_time_vs_size(scaling, save_path=timing)
    return [comparison, capacity, timing]


def export_report(
    directory: str | Path,
    df: pd.DataFrame,
    cfg: dict,
    scaling: list[dict] | None = None,
) -> tuple[str, list[str]]:
    """Return the ZIP path and six individual downloads in the original format."""
    files = [
        export_csv(directory, df),
        _write_summary(directory, df, cfg),
        save_config(directory, cfg),
        *export_graphs(directory, df, cfg, scaling),
    ]
    archive = _output(directory, "RAID_Report.zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for file in files:
            bundle.write(file, arcname=Path(file).name)
    return str(archive), files

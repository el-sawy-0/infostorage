"""
Matplotlib visualization helpers for the RAID Storage Benchmark Simulator.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import pandas as pd

from modules.raid_calculations import normalize_raid_level, usable_capacity_gb


_RAID_COLORS = {
    "RAID 0": "#2b6cb0",
    "RAID 1": "#2f855a",
    "RAID 5": "#dd6b20",
    "RAID 6": "#805ad5",
    "RAID 10": "#d69e2e",
}


def _save_figure_if_requested(fig: Figure, save_path: Optional[str]) -> None:
    if save_path:
        parent = os.path.dirname(os.path.abspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def _empty_plot(ax: Axes, title: str, message: str) -> None:
    ax.clear()
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color="#555555", transform=ax.transAxes)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_raid_comparison(
    df: pd.DataFrame,
    metric: str = "TotalTime_s",
    ax: Optional[Axes] = None,
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot a bar chart comparing RAID levels for a chosen numeric metric.

    Returns:
        Matplotlib Figure object.
    """
    if ax is None:
        fig = Figure(figsize=(6.5, 4.2), dpi=100)
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure
        ax.clear()

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        _empty_plot(ax, f"RAID Comparison ({metric})", "No simulation data available.")
        _save_figure_if_requested(fig, save_path)
        return fig

    if "RAID Type" not in df.columns or metric not in df.columns:
        _empty_plot(ax, f"RAID Comparison ({metric})", f"Missing column '{metric}' or 'RAID Type'.")
        _save_figure_if_requested(fig, save_path)
        return fig

    plot_df = df[["RAID Type", metric]].copy()
    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    plot_df = plot_df.dropna(subset=["RAID Type", metric])

    if plot_df.empty:
        _empty_plot(ax, f"RAID Comparison ({metric})", f"No valid numeric data for '{metric}'.")
        _save_figure_if_requested(fig, save_path)
        return fig

    grouped = plot_df.groupby("RAID Type", sort=False)[metric].mean()
    labels = [str(k) for k in grouped.index]
    values = [float(v) for v in grouped.values]
    colors = [_RAID_COLORS.get(lbl, "#4a5568") for lbl in labels]

    bars = ax.bar(labels, values, color=colors, edgecolor="#1a202c", linewidth=0.7, width=0.55)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.4g}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title(f"RAID Comparison by {metric}")
    ax.set_xlabel("RAID Level")
    ax.set_ylabel(metric)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    # Keep the legend above the value labels, even for five nearly equal bars.
    ax.margins(y=0.22)
    ax.legend(bars, labels, loc="upper center", ncol=len(labels), fontsize=8)
    fig.tight_layout()

    _save_figure_if_requested(fig, save_path)
    return fig


def plot_capacity_breakdown(
    num_disks: int,
    disk_size_gb: float,
    raid_level: str,
    ax: Optional[Axes] = None,
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot usable capacity vs. redundancy/parity overhead in GB for a RAID configuration.

    Returns:
        Matplotlib Figure object.
    """
    if ax is None:
        fig = Figure(figsize=(6.5, 4.2), dpi=100)
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure
        ax.clear()

    try:
        canonical = normalize_raid_level(raid_level)
        usable = usable_capacity_gb(num_disks, disk_size_gb, canonical)
        raw_total = float(num_disks) * float(disk_size_gb)
        overhead = max(0.0, raw_total - usable)
    except ValueError as exc:
        _empty_plot(ax, "Capacity Breakdown", f"Invalid configuration:\n{exc}")
        _save_figure_if_requested(fig, save_path)
        return fig

    if canonical == "RAID 0":
        overhead_label = "No Redundancy (0 GB)"
    elif canonical in ("RAID 1", "RAID 10"):
        overhead_label = "Mirror Overhead"
    elif canonical == "RAID 6":
        overhead_label = "Dual Parity Overhead"
    else:
        overhead_label = "Distributed Parity Overhead"

    categories = ["Usable Capacity", overhead_label]
    sizes = [usable, overhead]
    colors = ["#2b6cb0", "#cbd5e0" if overhead == 0 else "#e53e3e"]

    bars = ax.bar(categories, sizes, color=colors, edgecolor="#1a202c", linewidth=0.7, width=0.5)
    for bar, val in zip(bars, sizes):
        pct = (val / raw_total) * 100.0 if raw_total > 0 else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.1f} GB ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title(f"{canonical} Capacity Breakdown ({num_disks} x {disk_size_gb:g} GB = {raw_total:g} GB Raw)")
    ax.set_xlabel("Capacity Allocation")
    ax.set_ylabel("Capacity (GB)")
    ax.set_ylim(0, max(raw_total * 1.15, 1.0))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(bars, categories, loc="best", fontsize=8)
    fig.tight_layout()

    _save_figure_if_requested(fig, save_path)
    return fig


def plot_time_vs_size(
    results_list: list[dict[str, Any]],
    ax: Optional[Axes] = None,
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot execution time (s) versus dataset size across RAID levels.

    Accepts a list of result dicts containing at least `dataset_size` (or `Dataset Size`),
    `total_time_s` (or `TotalTime_s`), and optionally `raid_type` (or `RAID Type`).

    Returns:
        Matplotlib Figure object.
    """
    if ax is None:
        fig = Figure(figsize=(6.5, 4.2), dpi=100)
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure
        ax.clear()

    if not results_list:
        _empty_plot(ax, "Execution Time vs. Dataset Size", "No dataset size scaling results available.")
        _save_figure_if_requested(fig, save_path)
        return fig

    rows = []
    for item in results_list:
        if not isinstance(item, dict):
            continue
        size = item.get("dataset_size", item.get("Dataset Size"))
        time_s = item.get("total_time_s", item.get("TotalTime_s"))
        raid = item.get("raid_type", item.get("RAID Type", "RAID"))
        if size is not None and time_s is not None:
            try:
                rows.append((str(raid), float(size), float(time_s)))
            except (TypeError, ValueError):
                continue

    if not rows:
        _empty_plot(ax, "Execution Time vs. Dataset Size", "No valid (size, time) points to plot.")
        _save_figure_if_requested(fig, save_path)
        return fig

    df = pd.DataFrame(rows, columns=["RAID Type", "Dataset Size", "TotalTime_s"])
    for raid, group in df.groupby("RAID Type", sort=False):
        ordered = group.sort_values("Dataset Size")
        color = _RAID_COLORS.get(str(raid), None)
        ax.plot(
            ordered["Dataset Size"],
            ordered["TotalTime_s"],
            marker="o",
            linewidth=2,
            label=str(raid),
            color=color,
        )

    ax.set_title("Execution Time vs. Dataset Size")
    ax.set_xlabel("Dataset Size (Rows / MB)")
    ax.set_ylabel("Total Execution Time (s)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="RAID Level", loc="best", fontsize=8)
    fig.tight_layout()

    _save_figure_if_requested(fig, save_path)
    return fig

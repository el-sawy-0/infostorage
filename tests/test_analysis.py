"""Unit and acceptance tests for data_analysis.py and visualization.py."""

import pandas as pd
import pytest

from modules.data_analysis import (
    REQUIRED_REPORT_COLUMNS,
    append_run,
    create_empty_report_df,
    save_report_csv,
    summary_statistics,
)
from modules.visualization import (
    plot_capacity_breakdown,
    plot_raid_comparison,
    plot_time_vs_size,
)


def test_export_integrity_and_summary_statistics(tmp_path):
    """Acceptance Test 5: Verify RAID_Report.csv columns, numeric values, and summary stats."""
    df = create_empty_report_df()
    df = append_run(
        df,
        {
            "RAID Type": "RAID 0",
            "TotalTime_s": 0.04,
            "ReadTime_s": 0.018,
            "WriteTime_s": 0.022,
            "IOPS_effective": 5000.0,
            "Total Access Time": 0.04,
            "Number of Disks": 4,
            "Dataset Size": 1000,
            "Disk Load": 1200.0,
            "Usable Capacity": 800.0,
            "Rebuild Time": None,
        },
    )
    df = append_run(
        df,
        {
            "RAID Type": "RAID 5",
            "TotalTime_s": 0.08,
            "ReadTime_s": 0.03,
            "WriteTime_s": 0.05,
            "IOPS_effective": 3000.0,
            "Total Access Time": 0.08,
            "Number of Disks": 4,
            "Dataset Size": 1000,
            "Disk Load": 2388.0,
            "Usable Capacity": 600.0,
            "Rebuild Time": 0.012,
        },
    )

    out_csv = tmp_path / "RAID_Report.csv"
    save_report_csv(df, str(out_csv))
    assert out_csv.is_file()

    loaded = pd.read_csv(out_csv)
    for col in REQUIRED_REPORT_COLUMNS:
        assert col in loaded.columns
    assert pd.api.types.is_numeric_dtype(loaded["TotalTime_s"])
    assert pd.api.types.is_numeric_dtype(loaded["IOPS_effective"])

    stats = summary_statistics(loaded)
    assert stats["count"] == 2
    assert pytest.approx(stats["metrics"]["TotalTime_s"]["mean"], rel=1e-6) == 0.06
    assert pytest.approx(stats["metrics"]["IOPS_effective"]["median"], rel=1e-6) == 4000.0


def test_empty_dataframe_handling():
    empty = create_empty_report_df()
    stats = summary_statistics(empty)
    assert stats["count"] == 0
    assert stats["metrics"] == {}


def test_three_visualizations_and_png_export(tmp_path):
    df = pd.DataFrame(
        [
            {"RAID Type": "RAID 0", "TotalTime_s": 0.04},
            {"RAID Type": "RAID 1", "TotalTime_s": 0.06},
            {"RAID Type": "RAID 5", "TotalTime_s": 0.08},
        ]
    )
    p1 = tmp_path / "comp.png"
    p2 = tmp_path / "cap.png"
    p3 = tmp_path / "size.png"

    fig1 = plot_raid_comparison(df, metric="TotalTime_s", save_path=str(p1))
    fig2 = plot_capacity_breakdown(4, 200, "RAID 5", save_path=str(p2))
    fig3 = plot_time_vs_size(
        [
            {"raid_type": "RAID 0", "dataset_size": 1000, "total_time_s": 0.02},
            {"raid_type": "RAID 0", "dataset_size": 10000, "total_time_s": 0.15},
            {"raid_type": "RAID 5", "dataset_size": 1000, "total_time_s": 0.04},
            {"raid_type": "RAID 5", "dataset_size": 10000, "total_time_s": 0.30},
        ],
        save_path=str(p3),
    )

    assert fig1 is not None and p1.is_file() and p1.stat().st_size > 0
    assert fig2 is not None and p2.is_file() and p2.stat().st_size > 0
    assert fig3 is not None and p3.is_file() and p3.stat().st_size > 0

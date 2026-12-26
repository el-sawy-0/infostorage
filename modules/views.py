"""Read-only views for calculated values, event progress and benchmark tables."""

from html import escape
import pandas as pd

from modules.raid_calculations import usable_capacity_gb
from modules.session import LEVELS, metrics
from modules.data_analysis import summary_statistics

HEADER = """
<div class="mast">
  <svg width="34" height="38" viewBox="0 0 34 38" fill="none" stroke="currentColor"
       stroke-width="2" stroke-linejoin="round" aria-hidden="true">
    <ellipse cx="17" cy="8" rx="14" ry="5"/>
    <path d="M3 8v22a14 5 0 0028 0V8M3 15a14 5 0 0028 0M3 22a14 5 0 0028 0"/>
  </svg>
  <h1>RAID Storage Simulator</h1>
  <span>Information Storage &nbsp; / &nbsp; BNU</span>
</div>"""

HELP = """
## RAID reference

Let **N** be the number of disks and **S** the capacity of each disk in GB.

| Level | Layout | Minimum disks | Usable GB | Write penalty | Failure tolerance |
|---|---|---:|---|---:|---|
| RAID 0 | Striping | 2 | N × S | 1 | None |
| RAID 1 | Mirrored pairs | 2, even | (N / 2) × S | 2 | One disk per pair |
| RAID 5 | Rotating XOR parity | 3 | (N − 1) × S | 4 | One disk |
| RAID 6 | Rotating P and Q parity | 4 | (N − 2) × S | 6 | Two disks |
| RAID 10 | Striped mirrors | 4, even | (N / 2) × S | 2 | One disk per pair |

### Drive and workload formulas

- **Rotational latency** in ms = 60,000 / (2 × RPM)
- **Transfer time** in ms = 1,000 × I/O bytes / (MB/s × 1,024²)
- **Service time** in ms = seek time + rotational latency + transfer time
- **IOPS per disk** = 1,000 / service time in ms
- **Disk load** = host IOPS × (read fraction + write fraction × write penalty)
- **Storage efficiency** = 100 × usable capacity / raw capacity
- **Redundancy** = raw capacity − usable capacity
- **Disk counts** round up usable GB / disk GB and disk load / IOPS per disk.
  The larger count is the model's recommendation. Check minimum and even-count rules separately.

### Benchmarks and recovery

Apply drive settings in **RAID Calculations**. Load delimited files under **Data**.
Block mode stages rows before timing. File mode reads original bytes in strips and can use arbitrary files.
Choose the levels to compare independently of the primary level.

Total access time adds measured read and write times. Effective IOPS divides physical reads plus writes
by total access time in seconds. Average MB/s divides processed bytes by 1,024² and total access time.
Only full chunks contribute to latency statistics. The first partial chunk is shown separately.

Under **Block-Level Simulation**, simulate a RAID 5 failure, then rebuild the deleted virtual disk
by XORing survivors. The separate RAID 6 test calculates P by XOR and Q with coefficients in GF(2⁸),
recovers one or two missing data blocks, and checks the bytes. Both tests use demonstration data.

Use **Graphs** for comparisons and **Reports** for the run history, original CSV format, ZIP and logs.
Results belong to this page session. Save downloads before refreshing the browser.
"""

COMPARISON = ["Level", "Read (s)", "Write (s)", "Total (s)", "Effective IOPS",
              "MB/s", "Processed bytes", "Reads", "Writes"]
STATS = ["Level", "Full chunks", "Mean latency (s)", "Variance (s²)", "First partial chunk"]


def array_label(cfg):
    return f"{cfg['raid_level']} · {cfg['num_disks']} disks × {cfg['disk_size_gb']:g} GB"


def profile(session):
    cfg = session.cfg
    return (f'<div class="context"><b>{array_label(cfg)}</b>'
            f'<span>{escape(session.dataset.describe())}</span></div>')


def overview(cfg):
    m = metrics(cfg)
    items = [("Usable capacity", f'{m["usable"]:,g}', "GB"),
             ("Storage efficiency", f'{m["efficiency"]:.1f}', "%"),
             ("Redundancy", f'{m["redundancy"]:,g}', "GB"),
             ("Disk load", f'{m["load"]:,.2f}', "IOPS")]
    values = "".join(f"<div><span>{name}</span><strong>{value} <small>{unit}</small></strong></div>"
                     for name, value, unit in items)
    return (f'<div class="overview"><h2>Array overview</h2><span>{array_label(cfg)}</span></div>'
            f'<div class="metrics">{values}</div>')


def capacity_chart(cfg):
    n, size = cfg["num_disks"], cfg["disk_size_gb"]
    rows = []
    for level in LEVELS:
        try:
            usable = usable_capacity_gb(n, size, level)
            width = 100 * usable / (n * size)
            chart = (f'<div class="track"><div style="width:{width}%"></div></div>'
                     f'<strong>{usable:,g} GB</strong>')
        except ValueError as exc:
            chart = f'<span class="invalid">{escape(str(exc))}</span>'
        active = "primary-level" if level == cfg["raid_level"] else ""
        rows.append(f'<div class="bar {active}"><b>{level}</b>{chart}</div>')
    return f"""
    <div class="capacity">
      <h3>Capacity by RAID level</h3>
      <p>{n * size:,g} GB raw capacity across {n} disks</p>
      {''.join(rows)}
      <div class="key"><i></i>Usable <i></i>Redundancy</div>
    </div>"""


def dataset_card(data):
    if not data.paths:
        return """<div class="dataset"><h3>Benchmark dataset</h3>
          <p>Load CSV or TXT files, or start with the included sample.</p></div>"""
    return (f'<div class="dataset"><h3>Dataset ready</h3>'
            f'<p>{escape(data.describe())}</p></div>')


def calculations(cfg):
    m = metrics(cfg)
    rows = [
        ("Raw capacity", f'{m["raw"]:,g} GB'), ("Usable capacity", f'{m["usable"]:,g} GB'),
        ("Redundancy", f'{m["redundancy"]:,g} GB'), ("Efficiency", f'{m["efficiency"]:.2f}%'),
        ("Minimum disks", str(m["minimum"]) + (" (even)" if cfg["raid_level"] in ("RAID 1", "RAID 10") else "")),
        ("Write penalty", f'{m["penalty"]}×'),
        ("Rotational latency", f'{m["rotation"]:.4f} ms'), ("Transfer time", f'{m["transfer"]:.4f} ms'),
        ("Service time", f'{m["service"]:.4f} ms'), ("IOPS per disk", f'{m["iops"]:,.2f}'),
        ("Physical disk load", f'{m["load"]:,.2f} IOPS'),
        ("Disks for capacity", m["capacity_disks"]), ("Disks for performance", m["performance_disks"]),
        ("Recommended disks (max)", m["recommended"]),
    ]
    body = "".join(f"<tr><td>{key}</td><td>{value}</td></tr>" for key, value in rows)
    return (f'<div class="model"><h3>{array_label(cfg)}</h3>'
            f'<table><tbody>{body}</tbody></table></div>')


def progress(percent, message, error=False):
    style = "error" if error else ""
    return (f'<div class="progress-line {style}" role="status"><span>{escape(message)}</span>'
            f'<b>{percent:.0f}%</b></div><div class="track"><div style="width:{percent}%"></div></div>')


def tables(results):
    comp, stats = [], []
    for r in results:
        comp.append([r["raid_type"], f'{r["read_time"]:.6f}', f'{r["write_time"]:.6f}',
                     f'{r["total_access_time"]:.6f}', f'{r["total_iops"]:,.2f}',
                     f'{r["avg_throughput_mbps"]:,.4f}', f'{r["total_data_bytes"]:,}',
                     r["actual_reads"], r["actual_writes"]])
        mean, var = r["avg_block_latency"], r["var_block_latency"]
        stats.append([r["raid_type"], r["full_blocks"],
                      f"{mean:.6f}" if mean is not None else "—",
                      f"{var:.8f}" if var is not None else "—", r["partial_info"]])
    return pd.DataFrame(comp, columns=COMPARISON), pd.DataFrame(stats, columns=STATS)


def summary(df):
    stats = summary_statistics(df)
    if not stats["count"]:
        return "No results yet. Run a block or file simulation to begin."
    time = stats["metrics"]["TotalTime_s"]
    iops = stats["metrics"]["IOPS_effective"]["mean"]
    return (f"**{stats['count']} recorded runs** · Mean {time['mean']:.6f} s · "
            f"Median {time['median']:.6f} s · Std. dev. {time['std']:.6f} s · "
            f"Mean {iops:,.2f} IOPS")

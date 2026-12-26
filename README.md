# RAID Storage Benchmark Simulator

Information Storage · Benha National University

The local Gradio application connects the existing Python storage modules to a browser. Gradio provides file and folder uploads, a Pandas preview, streaming progress, session state and downloads without a separate frontend build. All timing and recovery operations run on the Python host.

## Start on Windows

Extract the ZIP. In PowerShell, change to the IS folder containing run.py. Use Python 3.12 (tested with 3.12.14). Install once in a virtual environment.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
~~~

Open the local URL printed in the terminal, usually http://127.0.0.1:7860. Stop with Ctrl+C. If activation scripts are disabled, use .\.venv\Scripts\python.exe in place of python for the install and launch commands. If Windows maps python to the Store, use the installed interpreter's full path or py -3.12 to create the environment.

## Eight tabs

1. **Dashboard** shows usable space, redundancy, efficiency, disk load and a comparison at the applied disk count. Choose **Use sample CSV** for a quick run. **Reset results** clears history and pending failure state while keeping the dataset, settings, log and previously saved exports.
2. **RAID Calculations** sets disk count, size, primary level, RPM, seek time, transfer rate, total IOPS, read percentage, strip KB and I/O bytes. Select **Apply & calculate** to share settings with both simulation tabs. The primary level controls the capacity graph. Select the benchmark levels separately.
3. **Data** accepts one or more CSV or delimited TXT files with headers. Choose **Load files** or **Load folder** after uploading. Folders are filtered to CSV/TXT. The app tries UTF-8 with optional BOM, then Latin-1. It counts all rows in chunks and previews the first 100 rows of the first file. Try data/sample_dataset.csv (10,039 rows) or data/sample_log.txt.
4. **Block-Level Simulation** stages the loaded dataset. Choose one or more levels and a positive row count per block (default 10,000). Select **Run block simulation**. The tables show read, write and total seconds, physical IOPS, throughput, staged bytes and latency statistics. In Fault tolerance, select a zero-based disk index, **Simulate Failure**, then **Rebuild**. The RAID 5 demonstration deletes a temporary virtual disk, recovers it with XOR and checks block digests. The time goes on the most recent RAID 5 row if present. **Reconstruct RAID 6** verifies one or two missing data blocks on a separate sample stripe using P and Q over GF(2^8). Both demonstrations leave the uploads untouched.
5. **File-Level Simulation** accepts the loaded dataset or direct files or a folder, including binary data. Set strip KB and levels, then **Run file simulation**. The engine writes actual byte chunks into VirtualDiskArray files and verifies reads. **Save Log** prepares a text download on either simulation tab and in Reports.
6. **Graphs** renders the existing Matplotlib comparisons, capacity breakdown and time vs. dataset size. Enlarge a chart or download its PNG. Refresh after changing settings. Run different sizes to see scaling.
7. **Reports** shows the session history and statistics. **Export Report** creates RAID_Report.zip and six individual downloads. They are RAID_Report.csv, Summary.txt, config.json, raid_comparison.png, capacity_breakdown.png and time_vs_size.png. CSV and settings can also be saved separately. **Load raid_performance.csv** opens the latest batch in the original four-column format. Before the first run it explicitly labels the supplied historical example.
8. **Help** explains the formulas, layouts, timing and recovery steps. See docs/project_documentation.pdf for the academic report, actual browser screenshots and source appendix.

## Interpreting results

| Level | Minimum disks | Usable GB (N disks of size S) | Write penalty |
|---|---|---|---|
| RAID 0 | 2 | N × S | 1 |
| RAID 1 | 2, even | N/2 × S | 2 |
| RAID 5 | 3 | (N − 1) × S | 4 |
| RAID 6 | 4 | (N − 2) × S | 6 |
| RAID 10 | 4, even | N/2 × S | 2 |

Service time in ms adds seek time, 30,000 / RPM and 1,000 × I/O bytes / (transfer MB/s × 1,024²). IOPS per disk equals 1,000 / service time. Physical load equals total IOPS × (read fraction + write fraction × penalty). At the defaults, RAID 5 yields 600 GB usable, 75% efficiency, about 140.89 IOPS per disk and 2,388 IOPS of load. The sizing recommendation takes the larger of the raw capacity and performance counts. Check minimum and pairing constraints separately.

- Benchmarks use temporary files on one host. OS caching and shared media affect timing. Model inputs such as RPM affect calculations, not imposed delays in the benchmark. Staging and byte checks are outside the read/write timers. MB uses 1,024² bytes.
- Block mode measures Pandas-serialized bytes, which may differ from source file length. Staging uses disk space and the engine dispatches up to 12 logical blocks per batch. File mode retains raw chunks in memory before staging. Choose inputs that fit available RAM and temporary storage.
- Dataset Size in the legacy report is rows for loaded datasets and MB for direct files. If a direct file is present, the scaling graph uses input MB for every point. The summary and config describe the current applied settings. Export before changing configurations if a report should cover a single setup.
- Use one operation at a time per session. Each session has independent configuration, history and recovery state. A page reload starts fresh. Durable files go to unique subdirectories under reports/. The original top-level report files and raid_performance.csv are separate historical examples. Downloads and session data are intended for local use.

## Implementation and validation

Run the suite with `python -m pytest -v`. The original four test files are unchanged. The migration was tested on Windows with Gradio 6.34.0 and Python 3.12.14. The complete suite passed 71 tests (46 original and 25 added), with zero failures.

- Created modules/gradio_app.py, modules/gradio.css, modules/views.py and modules/session.py for the layout, callbacks, input checks and per-session state.
- Created modules/simulation_worker.py and modules/reporting.py for queue-based progress, recovery actions and isolated report exports. The storage engine retains its ThreadPoolExecutor and per-disk locks. Matplotlib rendering is serialized.
- Added tests/test_gradio.py, tests/test_session.py, tests/test_worker.py and tests/test_reporting.py.
- Updated run.py, app.py, requirements.txt, this README and docs/project_documentation.pdf. The Tkinter interface was removed from app.py and its main entry point forwards to Gradio. No original source files were deleted. Generated Python and pytest caches are omitted.
- Updated modules/raid_simulation.py only for optional per-call staging chunk sizes and rollback of partially read chunks before a Latin-1 retry. Adjusted the comparison legend in modules/visualization.py to keep value labels visible. RAID algorithms, existing API calls, modules/raid_calculations.py and modules/data_analysis.py are preserved.

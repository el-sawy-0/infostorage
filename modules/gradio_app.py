"""Local Gradio application. The RAID engines remain in raid_simulation.py."""

from __future__ import annotations

from functools import wraps
from html import escape
from pathlib import Path

import gradio as gr
import pandas as pd

from modules import reporting, views
from modules.raid_simulation import CHUNK_ROWS
from modules.session import DEFAULTS, LEVELS, ROOT, Session

TITLE = "RAID Storage Simulator"
TABS = ("Dashboard", "RAID Calculations", "Data", "Block-Level Simulation",
        "File-Level Simulation", "Graphs", "Reports", "Help")
CSS = Path(__file__).with_name("gradio.css").read_text(encoding="utf-8")
IDLE = views.progress(0, "Ready to run")
NO_FAILURE = "No active RAID 5 failure."
NO_RECOVERY = "No RAID 6 reconstruction yet."


def action(fn):
    """Guard session mutations, preserving Gradio callback signatures."""
    @wraps(fn)
    def guarded(session, *args, **kwargs):
        try:
            with session.operation():
                return fn(session, *args, **kwargs)
        except Exception as exc:
            raise gr.Error(escape(str(exc))) from exc
    return guarded


def log_text(session):
    return "\n".join(session.logs)


@action
def calculate(session, *values):
    session.apply(*values)
    cfg = session.cfg
    info = views.profile(session)
    return (session, views.calculations(cfg), views.overview(cfg), views.capacity_chart(cfg),
            info, info, cfg["strip_size_kb"], "Configuration applied to both simulations.")


@action
def load_data(session, paths=None, folder=False):
    preview = session.load(paths, folder)
    data = session.dataset
    caption = (f"<b>{escape(data.describe())}</b><br>Previewing {len(preview)} rows "
               f"from {escape(Path(data.paths[0]).name)} · {len(preview.columns)} columns")
    info = views.profile(session)
    return session, preview, caption, views.dataset_card(data), info, info


def load_sample(session):
    return load_data(session, [ROOT / "data" / "sample_dataset.csv"])


def load_folder(session, paths):
    return load_data(session, paths, True)


def stream(session, mode, levels, chunk, source="Loaded dataset", files=None, folder=None):
    """Keep progress lightweight. Only send tables when a RAID level finishes."""
    results, percent = [], 0
    message = "Preparing inputs…"

    def frame(refresh=False, error=False):
        comparison, latency = views.tables(results) if refresh else (gr.skip(), gr.skip())
        return (session, views.progress(percent, message, error), comparison, latency,
                log_text(session), views.summary(session.history) if refresh else gr.skip(),
                session.cfg["strip_size_kb"] if results and refresh else gr.skip())

    try:
        with session.operation():
            try:
                yield frame(True)
                for event in session.simulate(mode, levels, chunk, source, files, folder):
                    kind = event[0]
                    if kind == "progress":
                        percent, message = event[1:]
                    elif kind == "result_row":
                        results.append(event[1])
                    else:
                        message = event[1]
                    yield frame(kind == "result_row")
                percent = 100
                count = results[0]["files_processed"]
                message = (f"Completed and verified · {len(results)} RAID "
                           f"{'level' if len(results) == 1 else 'levels'} · "
                           f"{count} {'file' if count == 1 else 'files'}")
                yield frame(True)
            except Exception as exc:
                message = str(exc)
                session.logs.append(f"[Error] {message}")
                yield frame(True, error=True)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def run_blocks(session, levels, chunk):
    yield from stream(session, "Block-Level", levels, chunk)


def run_files(session, levels, chunk, source, files, folder):
    yield from stream(session, "File-Level", levels, chunk, source, files, folder)


@action
def fail_disk(session, disk):
    return session, session.failure(disk), log_text(session)


@action
def rebuild(session):
    return session, session.recover(), log_text(session)


@action
def reconstruct(session, missing):
    return session, session.recover(missing), log_text(session)


@action
def graphs(session):
    paths = session.charts()
    unit = "MB" if any(p["rows"] is None for p in session.scaling) else "rows"
    return session, *paths, paths, f"Time vs. size uses {unit} for this session."


@action
def export_report(session):
    directory = session.output("report")
    archive, paths = reporting.export_report(directory, session.history, session.cfg, session.points())
    session.logs.append(f"[Export] Saved the full report in reports/{directory.name}.")
    return session, archive, paths, log_text(session)


@action
def export_csv(session):
    path = reporting.export_csv(session.output("csv"), session.history)
    session.logs.append("[Export] Saved RAID_Report.csv.")
    return session, [path], log_text(session)


@action
def save_config(session):
    path = reporting.save_config(session.output("config"), session.cfg)
    session.logs.append("[Export] Saved config.json.")
    return session, [path], log_text(session)


@action
def save_log(session):
    path = reporting.save_log(session.output("log"), log_text(session))
    return gr.update(value=path, visible=True)


@action
def load_performance(session):
    path = session.performance or ROOT / "raid_performance.csv"
    df = pd.read_csv(path)
    label = "Latest simulation" if session.performance else "Supplied historical example"
    session.logs.append(f"[Log] {label} · loaded {len(df)} performance records.")
    return session, df, str(path), label, log_text(session)


def reports_view(session):
    return session.history, views.summary(session.history), log_text(session)


def navigate(target, button, tabs):
    button.click(lambda: gr.Tabs(selected=target), outputs=tabs, queue=False,
                 show_progress="hidden", api_visibility="private")


def button(label, primary=False, **kwargs):
    return gr.Button(label, variant="primary" if primary else "secondary", **kwargs)


def numbers(fields):
    controls = []
    for i in range(0, len(fields), 2):
        with gr.Row():
            for label, value in fields[i:i + 2]:
                controls.append(gr.Number(label=label, value=value, min_width=120))
    return controls


def log_box(state):
    logs = gr.Textbox(label="Session log", lines=5, max_lines=12, interactive=False,
                      autoscroll=True, elem_classes="log")
    with gr.Row():
        save = button("Save Log", scale=0)
        download = gr.DownloadButton("Download log", visible=False, scale=0)
    save.click(save_log, state, download)
    return logs, download


def recovery(state, logs):
    gr.Markdown("### Fault tolerance\nThese tests use separate sample data and leave uploaded files untouched.")
    with gr.Row():
        with gr.Column(elem_classes="raid-panel"):
            gr.Markdown("#### RAID 5 · XOR rebuild")
            disk = gr.Number(value=1, label="Disk index to remove (starts at 0)")
            with gr.Row():
                fail = button("Simulate Failure")
                repair = button("Rebuild")
            status5 = gr.Markdown(NO_FAILURE)
        with gr.Column(elem_classes="raid-panel"):
            gr.Markdown("#### RAID 6 · P and Q parity")
            missing = gr.Radio([1, 2], value=2, label="Missing data blocks")
            recover = button("Reconstruct RAID 6")
            status6 = gr.Markdown(NO_RECOVERY)
    fail.click(fail_disk, [state, disk], [state, status5, logs])
    repair.click(rebuild, state, [state, status5, logs])
    recover.click(reconstruct, [state, missing], [state, status6, logs])
    return status5, status6


def simulation_tab(state, default, mode, tabs, summary, strip_input):
    block = mode == "Block-Level"
    gr.Markdown(f"## {mode} Simulation")
    with gr.Row(equal_height=True):
        profile = gr.HTML(views.profile(default), scale=5)
        navigate("calc", button("Edit configuration", scale=0), tabs)
        navigate("data", button("Open Data", scale=0), tabs)
    extra = []
    if not block:
        source = gr.Radio(["Loaded dataset", "Files", "Folder"], value="Loaded dataset",
                          label="File source", info="Copy original file bytes in strip-sized chunks.")
        files = gr.File(label="Choose files", file_count="multiple", visible=False, height=135)
        folder = gr.File(label="Choose a folder", file_count="directory", visible=False, height=135)
        source.change(lambda s: (gr.update(visible=s == "Files"), gr.update(visible=s == "Folder")),
                      source, [files, folder], queue=False, api_visibility="private")
        extra = [source, files, folder]
    with gr.Row(equal_height=True):
        levels = gr.CheckboxGroup(choices=LEVELS, value=LEVELS[:3],
                                  label="RAID levels to compare", scale=5)
        chunk = gr.Number(label="Rows per block" if block else "Strip size (KB)",
                          value=CHUNK_ROWS if block else default.cfg["strip_size_kb"], min_width=155)
        run = button("Run block simulation" if block else "Run file simulation", True, scale=0, min_width=208)
    status = gr.HTML(IDLE)
    comp = gr.Dataframe(label="Measured performance", value=views.tables([])[0],
                        interactive=False, max_height=280)
    latency = gr.Dataframe(label="Full chunk statistics", value=views.tables([])[1],
                           interactive=False, max_height=250)
    logs, download = log_box(state)
    run.click(run_blocks if block else run_files, [state, levels, chunk, *extra],
              [state, status, comp, latency, logs, summary, strip_input],
              show_progress="minimal", show_progress_on=status, concurrency_limit=4,
              api_name="run_blocks" if block else "run_files")
    return profile, chunk, logs, (status, comp, latency, logs, download)


def build_app():
    default = Session()
    with gr.Blocks(title=TITLE, analytics_enabled=False, delete_cache=(3600, 86400)) as app:
        state = gr.State(default, delete_callback=Session.close)
        gr.HTML(views.HEADER)
        with gr.Tabs(selected="home", elem_id="navigation") as tabs:
            with gr.Tab(TABS[0], id="home"):
                overview = gr.HTML(views.overview(default.cfg))
                with gr.Row(equal_height=True):
                    with gr.Column(scale=3, elem_classes="raid-panel"):
                        chart = gr.HTML(views.capacity_chart(default.cfg))
                        navigate("calc", button("Edit configuration"), tabs)
                    with gr.Column(scale=2, elem_classes="raid-panel"):
                        dataset = gr.HTML(views.dataset_card(default.dataset))
                        with gr.Row():
                            sample = button("Use sample CSV", True)
                            navigate("data", button("Open Data"), tabs)
                        gr.HTML('<div class="split"><h3>Run a benchmark</h3>'
                                '<p>Compare row blocks or copy complete files into virtual disks.</p></div>')
                        with gr.Row():
                            navigate("block", button("Block-Level Simulation"), tabs)
                            navigate("file", button("File-Level Simulation"), tabs)
                with gr.Row(equal_height=True):
                    recent = gr.Markdown(views.summary(default.history), elem_classes="summary")
                    reset = button("Reset results", scale=0)
                gr.Markdown("Virtual disks share one host. OS caching and local storage affect these timings.",
                            elem_classes="note")

            with gr.Tab(TABS[1], id="calc"):
                gr.Markdown("## RAID Calculations")
                with gr.Row():
                    with gr.Column(scale=5, elem_classes="raid-panel"):
                        gr.Markdown("### Array and workload")
                        disks, capacity = numbers([("Number of disks", 4), ("Disk capacity (GB)", 200)])
                        level = gr.Dropdown(LEVELS, value=DEFAULTS[2], label="Primary RAID level")
                        inputs = [disks, capacity, level, *numbers(list(zip(
                            ["Spindle speed (RPM)", "Seek time (ms)", "Transfer rate (MB/s)",
                             "Total IOPS", "Read share (%)", "Strip size (KB)", "I/O size (bytes)"],
                            DEFAULTS[3:])))]
                        apply = button("Apply & calculate", True)
                        applied = gr.Markdown("Apply settings here before running a benchmark.")
                    with gr.Column(scale=6, elem_classes="raid-panel"):
                        model = gr.HTML(views.calculations(default.cfg))

            with gr.Tab(TABS[2], id="data"):
                gr.Markdown("## Data\nChoose CSV or delimited TXT files with a header. "
                            "Folder loading includes only CSV and TXT files.")
                with gr.Row():
                    with gr.Column():
                        uploads = gr.File(label="Dataset files", file_count="multiple",
                                          file_types=[".csv", ".txt"], height=135)
                        load = button("Load files", True)
                    with gr.Column():
                        directory = gr.File(label="Dataset folder", file_count="directory", height=135)
                        from_dir = button("Load folder")
                with gr.Row(equal_height=True):
                    description = gr.HTML("No dataset loaded", scale=5)
                    sample2 = button("Use sample CSV", scale=0)
                preview = gr.Dataframe(label="Pandas preview · first 100 rows", interactive=False,
                                       max_height=390, wrap=False)
                with gr.Row():
                    navigate("block", button("Block-Level Simulation"), tabs)
                    navigate("file", button("File-Level Simulation"), tabs)

            with gr.Tab(TABS[3], id="block") as block_tab:
                b_profile, _, b_logs, b_reset = simulation_tab(
                    state, default, "Block-Level", tabs, recent, inputs[8])
                status5, status6 = recovery(state, b_logs)

            with gr.Tab(TABS[4], id="file") as file_tab:
                f_profile, strip, f_logs, f_reset = simulation_tab(
                    state, default, "File-Level", tabs, recent, inputs[8])

            with gr.Tab(TABS[5], id="graphs") as graphs_tab:
                gr.Markdown("## Graphs\nThe comparison uses mean total time by level. "
                            "Capacity follows the applied primary level.")
                with gr.Row():
                    plots = [gr.Image(label=label, interactive=False, format="png", type="filepath",
                                      buttons=["fullscreen", "download"], height=300)
                             for label in ("RAID comparison", "Capacity breakdown", "Time vs. dataset size")]
                graph_units = gr.Markdown()
                refresh = button("Refresh graphs and export PNGs", True)
                pngs = gr.File(label="Download PNG files", file_count="multiple", interactive=False)
                for event in (refresh.click, graphs_tab.select):
                    event(graphs, state, [state, *plots, pngs, graph_units])

            with gr.Tab(TABS[6], id="reports") as reports_tab:
                gr.Markdown("## Reports")
                summary = gr.Markdown(views.summary(default.history))
                history = gr.Dataframe(value=default.history, interactive=False,
                                       label="Session history", max_height=310)
                gr.Markdown("Dataset Size is in rows for Data inputs and MB for direct file uploads. "
                            "Exports use the current configuration and all recorded runs.")
                with gr.Row():
                    export = button("Export Report", True)
                    csv = button("Export CSV")
                    config = button("Save config.json")
                    performance = button("Load raid_performance.csv")
                with gr.Row():
                    zip_file = gr.File(label="Last full report (.zip)", interactive=False, elem_classes="compact-file")
                    report_files = gr.File(label="Individual files", file_count="multiple", interactive=False, elem_classes="compact-file")
                with gr.Accordion("Performance CSV and session log", open=True):
                    perf_caption = gr.Markdown()
                    with gr.Row():
                        perf_view = gr.Dataframe(label="Performance log", interactive=False, scale=3)
                        perf_file = gr.File(label="Performance CSV", interactive=False, elem_classes="compact-file")
                    report_logs, saved_log = log_box(state)
                reports_tab.select(reports_view, state, [history, summary, report_logs])
                export.click(export_report, state, [state, zip_file, report_files, report_logs])
                csv.click(export_csv, state, [state, report_files, report_logs])
                config.click(save_config, state, [state, report_files, report_logs])
                performance.click(load_performance, state, [state, perf_view, perf_file, perf_caption, report_logs])

            with gr.Tab(TABS[7], id="help"):
                gr.Markdown(views.HELP, elem_classes="guide")

        apply.click(calculate, [state, *inputs],
                    [state, model, overview, chart, b_profile, f_profile, strip, applied])
        data_outputs = [state, preview, description, dataset, b_profile, f_profile]
        load.click(load_data, [state, uploads], data_outputs)
        from_dir.click(load_folder, [state, directory], data_outputs)
        for btn in (sample, sample2):
            btn.click(load_sample, state, data_outputs)
        for tab, logs in ((block_tab, b_logs), (file_tab, f_logs)):
            tab.select(log_text, state, logs, show_progress="hidden")

        clear = [*plots, pngs, graph_units, zip_file, report_files, perf_caption, perf_view,
                 perf_file]

        @action
        def reset_session(session):
            session.reset()
            sim = [IDLE, *views.tables([]), log_text(session), gr.update(value=None, visible=False)]
            return [session, views.summary(session.history), *sim, *sim, NO_FAILURE, NO_RECOVERY,
                    *reports_view(session), *([None] * len(clear)), gr.update(value=None, visible=False)]

        reset.click(reset_session, state, [state, recent, *b_reset, *f_reset, status5, status6,
                                           history, summary, report_logs, *clear, saved_log])
    return app.queue(default_concurrency_limit=4)


def main():
    theme = gr.themes.Base(primary_hue="teal", neutral_hue="slate",
                           font=["Segoe UI", "Arial", "sans-serif"])
    build_app().launch(server_name="127.0.0.1", share=False, theme=theme, css=CSS,
                       footer_links=[], allowed_paths=[str(ROOT / "reports"),
                                                       str(ROOT / "raid_performance.csv")])

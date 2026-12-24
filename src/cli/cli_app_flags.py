from pathlib import Path

import click

from actions import CONSOLE, load_sequence, load_sequences, process_image, process_sequence, process_sequence_interval, render_sequence_table, resolve_dataset_root, save_detections_for_sequence, select_sequence_indices
from processing import process_image_debug
from evaluation import (
    render_edge_detection_evaluation_report,
    render_polygon_detection_report,
    reset_edge_detection_evaluation,
    reset_polygon_iou_evaluation,
    record_polygon_iou_sample,
    _evaluate_edge_detection_sample_rows,
    _side_hough_params,
)
from result_viewer import run_result_viewer, _scaled_sample, _best_segment_S, _BAND_HALF_WIDTH
from .settings import CLISettings, SETTINGS_FILE


def _stage_quality(sample, stages, stage: int) -> float:
    """Returns quality score in [0,1] for the given stage. Lower = worse frame."""
    try:
        scale = stages.proc_scale
        proc_sample = _scaled_sample(sample, scale) if abs(scale - 1.0) > 1e-6 else sample
        bw = _BAND_HALF_WIDTH * scale
        edge_rows = _evaluate_edge_detection_sample_rows(
            proc_sample, stages.edge_mask, bw, stages.angles,
        )
        if not edge_rows:
            return 1.0  # no annotations → not interesting
        if stage == 2:
            return sum(r.side_fill for r in edge_rows) / len(edge_rows)
        if stage == 3:
            detected = 0
            for r in edge_rows:
                theta_gt, *_ = _side_hough_params(r.x1, r.y1, r.x2, r.y2)
                s, _confidence = _best_segment_S(
                    r.x1, r.y1, r.x2, r.y2, theta_gt,
                    stages.segments, stages.delta_theta, stages.rho_epsilon,
                )
                if s > 0.0:
                    detected += 1
            return detected / len(edge_rows)
        if stage == 1:
            mags = [r.side_fill for r in edge_rows]  # proxy: use fill
            return sum(mags) / len(mags)
    except Exception:
        pass
    return 1.0


def _select_worst_indices(
    dataset,
    sample_indices: list[int],
    worst_n: int,
    stage: int,
) -> list[int]:
    scored: list[tuple[int, float]] = []
    total = len(sample_indices)
    for pos, idx in enumerate(sample_indices, 1):
        click.echo(f"\rRanking frames {pos}/{total}...", nl=False)
        sample = dataset[idx]
        if not sample.annotations:
            continue
        try:
            _, _, stages = process_image_debug(sample)
            q = _stage_quality(sample, stages, stage)
            scored.append((idx, q))
        except Exception:
            pass
    click.echo()
    scored.sort(key=lambda x: x[1])  # ascending: worst first
    return [idx for idx, _ in scored[:worst_n]]


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "-d",
    "--dataset-root",
    type=str,
    required=False,
    help="Dataset root path or last-folder alias from config/settings.json datasets_paths.",
)
@click.option(
    "-s",
    "--sequence",
    type=str,
    required=False,
    help="Sequence name inside the dataset root.",
)
@click.option(
    "-f",
    "--filename",
    type=str,
    multiple=True,
    help="Process file(s) inside --sequence. Use comma-separated names for multiple files.",
)
@click.option(
    "-n",
    "--interval",
    type=click.IntRange(min=1),
    default=None,
    help="Process every nth image inside --sequence.",
)
@click.option(
    "-a",
    "--annotated-only",
    is_flag=True,
    default=False,
    help="Process only images with annotations. Can be combined with --interval.",
)
@click.option(
    "--viewer",
    is_flag=True,
    default=False,
    help="Open an interactive viewer for the selected images instead of processing summaries.",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Enable debug overlay in viewer (stage selection + per-side metrics). Requires --viewer.",
)
@click.option(
    "--worst",
    type=click.IntRange(min=1),
    default=None,
    help="Show only N worst frames ranked by --worst-stage metric. Requires --viewer --debug.",
)
@click.option(
    "--worst-stage",
    type=click.IntRange(min=1, max=4),
    default=3,
    show_default=True,
    help="Pipeline stage used to rank worst frames: 1=magnitude 2=edges 3=segments 4=polygons.",
)
@click.option(
    "-l",
    "--list-datasets",
    is_flag=True,
    default=False,
    help="List configured dataset roots and exit.",
)
@click.option(
    "-ls",
    "--list-sequences",
    is_flag=True,
    default=False,
    help="List available sequences in selected dataset root and exit.",
)
def main(
    dataset_root: str | None,
    sequence: str | None,
    filename: tuple[str, ...],
    interval: int | None,
    annotated_only: bool,
    viewer: bool,
    debug: bool,
    worst: int | None,
    worst_stage: int,
    list_datasets: bool,
    list_sequences: bool,
) -> None:
    settings = CLISettings().load(SETTINGS_FILE)

    if list_datasets and list_sequences:
        click.echo("Use only one of --list-datasets or --list-sequences.")
        raise SystemExit(2)
    if filename and interval is not None:
        click.echo("Use only one of --filename or --interval.")
        raise SystemExit(2)
    if filename and annotated_only:
        click.echo("Use --annotated-only with sequence or interval processing, not --filename.")
        raise SystemExit(2)
    filenames = [
        part.strip()
        for raw_filename in filename
        for part in raw_filename.split(",")
        if part.strip()
    ]

    if list_datasets:
        if not settings.datasets_paths:
            click.echo(
                "No dataset roots configured in config/settings.json (datasets_paths).")
            return
        click.echo("Configured dataset roots:")
        name_width = max(len(path.name) for path in settings.datasets_paths)
        for path in settings.datasets_paths:
            resolved = settings.resolve_configured_dataset_path(path)
            if resolved is None:
                click.echo(
                    f"- {path.name:<{name_width}} | {path} [unavailable]")
                continue
            click.echo(f"- {path.name:<{name_width}} | {resolved} [valid]")
        return

    if not dataset_root:
        click.echo("--dataset-root is required unless --list-datasets is used.")
        raise SystemExit(2)

    resolved_root = resolve_dataset_root(Path(dataset_root))

    if resolved_root is None:
        click.echo(
            "Invalid --dataset-root. Use a valid path or a unique configured folder name from datasets_paths.")
        raise SystemExit(1)

    if list_sequences:
        datasets = load_sequences(resolved_root)
        if not datasets:
            click.echo(f"No sequence datasets found in: {resolved_root}")
            raise SystemExit(1)
        render_sequence_table(datasets)
        return

    if not sequence:
        click.echo("--sequence is required unless --list-sequences is used.")
        raise SystemExit(2)

    selected_ds = load_sequence(resolved_root, sequence)
    if selected_ds is None:
        click.echo(
            f"Sequence '{sequence}' was not found in dataset root: {resolved_root}")
        raise SystemExit(1)

    if viewer:
        try:
            sample_indices = select_sequence_indices(
                selected_ds,
                interval=interval,
                annotated_only=annotated_only,
                filenames=filenames,
            )
        except ValueError as exc:
            click.echo(str(exc))
            raise SystemExit(1)

        if worst is not None:
            if not debug:
                click.echo("--worst requires --debug to compute per-side metrics.")
                raise SystemExit(2)
            stage_names = {1: "magnitude", 2: "edges", 3: "segments", 4: "polygons"}
            click.echo(
                f"Ranking {len(sample_indices)} frames by stage {worst_stage} "
                f"({stage_names.get(worst_stage, '?')}) — this may take a moment..."
            )
            sample_indices = _select_worst_indices(
                selected_ds, sample_indices, worst, worst_stage,
            )
            if not sample_indices:
                click.echo("No annotated frames found to rank.")
                raise SystemExit(1)
            click.echo(f"Opening viewer with {len(sample_indices)} worst frame(s).")

        run_result_viewer(selected_ds, sample_indices, debug=debug)
        return

    if interval is not None:
        def print_progress(position, total, sample) -> None:
            click.echo(
                f"Processing image {position}/{total}: {sample.filename}")

        result = process_sequence_interval(
            selected_ds,
            interval,
            progress_callback=print_progress,
            annotated_only=annotated_only,
        )
        target_description = "annotated images" if annotated_only else "images"
        click.echo(
            f"Processed {result.processed_count} {target_description} from sequence "
            f"'{selected_ds.sequence_name}' with interval {interval}."
        )
        if result.avg_elapsed_ms is not None:
            click.echo(
                f"Average total processing time: {result.avg_elapsed_ms:.2f} ms/image.")
        if result.output_path is not None:
            click.echo(f"Saved annotations to: {result.output_path}")
        return

    if not filenames:
        def print_progress(position, total, sample) -> None:
            click.echo(
                f"Processing image {position}/{total}: {sample.filename}")

        if annotated_only:
            result = process_sequence_interval(
                selected_ds,
                1,
                progress_callback=print_progress,
                annotated_only=True,
            )
            click.echo(
                f"Processed {result.processed_count} annotated images from sequence "
                f"'{selected_ds.sequence_name}'."
            )
        else:
            result = process_sequence(
                selected_ds,
                progress_callback=print_progress,
            )
            click.echo(f"Processed whole sequence '{selected_ds.sequence_name}'.")
        if result.avg_elapsed_ms is not None:
            click.echo(
                f"Average total processing time: {result.avg_elapsed_ms:.2f} ms/image.")
        if result.output_path is not None:
            click.echo(f"Saved annotations to: {result.output_path}")
        return

    try:
        sample_indices = select_sequence_indices(selected_ds, filenames=filenames)
    except ValueError as exc:
        click.echo(str(exc))
        raise SystemExit(1)

    elapsed_times_ms: list[float] = []
    detections_for_run = []
    reset_edge_detection_evaluation()
    reset_polygon_iou_evaluation()
    for position, sample_index in enumerate(sample_indices, start=1):
        loaded_sample = selected_ds[sample_index]
        click.echo(
            f"Processing image {position}/{len(filenames)}: {loaded_sample.filename}"
        )
        detections, elapsed_ms, stages = process_image_debug(loaded_sample)
        detections_for_run.extend(detections)
        elapsed_times_ms.append(elapsed_ms)
        if loaded_sample.annotations:
            record_polygon_iou_sample(loaded_sample, stages.polygons)

    render_edge_detection_evaluation_report(CONSOLE)
    render_polygon_detection_report(CONSOLE)
    output_path = save_detections_for_sequence(selected_ds, detections_for_run)

    click.echo(
        f"Processed {len(filenames)} files from sequence '{selected_ds.sequence_name}'."
    )
    if len(elapsed_times_ms) == 1:
        click.echo(f"Total processing time: {elapsed_times_ms[0]:.2f} ms.")
    elif elapsed_times_ms:
        avg_elapsed_ms = sum(elapsed_times_ms) / len(elapsed_times_ms)
        click.echo(
            f"Average total processing time: {avg_elapsed_ms:.2f} ms/image.")
    click.echo(f"Saved annotations to: {output_path}")


if __name__ == "__main__":
    main()

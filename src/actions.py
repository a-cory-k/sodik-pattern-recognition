from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from rich.console import Console
from rich.table import Table

from annotation_classes import InstanceAnnotation, ImageSample
from dataset import DataLoader, SequenceDataset
from cli.settings import CLISettings, SETTINGS_FILE
from evaluation import (
    render_edge_detection_evaluation_report,
    reset_edge_detection_evaluation,
)
from processing import process_image

from loguru import logger

CONSOLE = Console()


@dataclass
class ProcessingRunResult:
    processed_count: int
    avg_elapsed_ms: float | None
    output_path: Path | None


def process_sequence(
    sequence: SequenceDataset,
    batch_size: int = 4,
    num_workers: int = 4,
    progress_callback: Callable[[int, int, ImageSample], None] | None = None,
    annotated_only: bool = False,
) -> ProcessingRunResult:
    if annotated_only:
        indices = _annotated_sample_indices(sequence)
        return _process_sequence_indices(
            sequence,
            indices,
            progress_callback=progress_callback,
        )

    elapsed_times_ms: list[float] = []
    detections_for_run: list[InstanceAnnotation] = []
    reset_edge_detection_evaluation()

    loader = DataLoader(
        dataset=sequence,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    total = len(sequence)
    processed_count = 0
    for batch in loader:
        for image_sample in batch:
            processed_count += 1
            if progress_callback is not None:
                progress_callback(processed_count, total, image_sample)
            detections, elapsed_ms = process_image(
                image_sample,
            )
            
            detections_for_run.extend(detections)
            elapsed_times_ms.append(elapsed_ms)

    if not elapsed_times_ms:
        return ProcessingRunResult(0, None, None)

    render_edge_detection_evaluation_report(CONSOLE)
    output_path = _save_run_detections(sequence, detections_for_run)
    return ProcessingRunResult(
        len(elapsed_times_ms),
        sum(elapsed_times_ms) / len(elapsed_times_ms),
        output_path,
    )


def process_sequence_interval(
    sequence: SequenceDataset,
    interval: int,
    progress_callback: Callable[[int, int, ImageSample], None] | None = None,
    annotated_only: bool = False,
) -> ProcessingRunResult:
    if interval < 1:
        raise ValueError("Interval must be at least 1.")

    indices = select_sequence_indices(
        sequence,
        interval=interval,
        annotated_only=annotated_only,
    )
    return _process_sequence_indices(
        sequence,
        indices,
        progress_callback=progress_callback,
    )


def process_annotated_sequence(
    sequence: SequenceDataset,
    progress_callback: Callable[[int, int, ImageSample], None] | None = None,
) -> ProcessingRunResult:
    return _process_sequence_indices(
        sequence,
        _annotated_sample_indices(sequence),
        progress_callback=progress_callback,
    )


def _annotated_sample_indices(sequence: SequenceDataset) -> list[int]:
    return [
        idx
        for idx, sample in enumerate(sequence.samples)
        if sample.annotations
    ]


def select_sequence_indices(
    sequence: SequenceDataset,
    *,
    interval: int | None = None,
    annotated_only: bool = False,
    filenames: list[str] | None = None,
) -> list[int]:
    if filenames:
        index_by_filename = {
            sample.filename: idx for idx, sample in enumerate(sequence.samples)
        }
        missing_filenames = [
            name for name in filenames if name not in index_by_filename]
        if missing_filenames:
            raise ValueError(
                f"Files not found in sequence '{sequence.sequence_name}': "
                + ", ".join(missing_filenames)
            )
        return [index_by_filename[name] for name in filenames]

    indices = (
        _annotated_sample_indices(sequence)
        if annotated_only
        else list(range(len(sequence)))
    )
    if interval is not None:
        if interval < 1:
            raise ValueError("Interval must be at least 1.")
        indices = indices[::interval]
    return indices


def _process_sequence_indices(
    sequence: SequenceDataset,
    indices: list[int],
    progress_callback: Callable[[int, int, ImageSample], None] | None = None,
) -> ProcessingRunResult:
    elapsed_times_ms: list[float] = []
    detections_for_run: list[InstanceAnnotation] = []
    reset_edge_detection_evaluation()

    for position, sample_index in enumerate(indices, start=1):
        loaded_sample = sequence[sample_index]
        if progress_callback is not None:
            progress_callback(position, len(indices), loaded_sample)
        detections, elapsed_ms = process_image(
            loaded_sample,
        )
        detections_for_run.extend(detections)
        elapsed_times_ms.append(elapsed_ms)

    if not elapsed_times_ms:
        return ProcessingRunResult(0, None, None)

    render_edge_detection_evaluation_report(CONSOLE)
    output_path = _save_run_detections(sequence, detections_for_run)
    return ProcessingRunResult(
        len(elapsed_times_ms),
        sum(elapsed_times_ms) / len(elapsed_times_ms),
        output_path,
    )


def save_detections_for_sequence(
    sequence: SequenceDataset,
    detections: list[InstanceAnnotation],
) -> Path:
    return _save_run_detections(sequence, detections)


def _save_run_detections(
    sequence: SequenceDataset,
    detections: list[InstanceAnnotation],
) -> Path:
    settings = CLISettings().load(SETTINGS_FILE)
    dataset_name = Path(sequence.dataset_root).name
    output_name = f"{dataset_name}_{sequence.sequence_name}.json"
    output_path = settings.output_dir.expanduser() / output_name
    return sequence.save_annotations_json(
        detections,
        output_path=output_path,
        description=f"Detections for {dataset_name}/{sequence.sequence_name}",
    )


def resolve_dataset_root(dataset_root_arg: Path) -> Path | None:
    settings = CLISettings().load(SETTINGS_FILE)
    candidate = Path(dataset_root_arg).expanduser()
    if candidate.exists() and candidate.is_dir():
        return candidate

    valid = settings.resolved_dataset_paths()
    matches = [path for path in valid if path.name.lower() ==
               candidate.name.lower()]
    if len(matches) == 1:
        logger.debug(
            f"Resolved dataset root '{dataset_root_arg}' to {matches[0]}")
        return matches[0]
    logger.error(
        f"Could not resolve dataset root '{dataset_root_arg}'. No exact name match found in configured dataset paths.")
    return None


def load_sequences(dataset_root: Path, load_annotations: bool = False) -> list[SequenceDataset]:
    dataset_path = resolve_dataset_root(dataset_root)
    if dataset_path is None:
        raise SystemExit("Invalid dataset root (path or alias).")

    datasets: list[SequenceDataset] = []
    for child in sorted(dataset_path.iterdir()):
        if not child.is_dir():
            continue

        ds = SequenceDataset(child, load_annotations=load_annotations)
        if len(ds) > 0:
            datasets.append(ds)
    return datasets


def load_sequence(dataset_root: Path | str, sequence_name: str) -> SequenceDataset | None:
    if isinstance(dataset_root, str):
        dataset_root = Path(dataset_root)
    dataset_path = resolve_dataset_root(dataset_root)
    if dataset_path is None:
        raise SystemExit("Invalid dataset root (path or alias).")

    sequence_path = dataset_path / sequence_name
    if not sequence_path.exists() or not sequence_path.is_dir():
        return None

    return SequenceDataset(sequence_path)


def load_sequence_from_path(sequence_path: Path | str) -> SequenceDataset:
    return SequenceDataset(sequence_path)


def find_sequence(datasets: list[SequenceDataset], sequence_name: str) -> SequenceDataset | None:
    sequence_name_lower = sequence_name.lower()
    for ds in datasets:
        if ds.sequence_name.lower() == sequence_name_lower:
            return ds
    return None


def render_sequence_table(datasets: list[SequenceDataset], title: str = "Available datasets") -> None:
    table = Table(title=title)
    table.add_column("Sequence", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Anno")
    table.add_column("Formats")

    for ds in datasets:
        anno_status = "YES" if ds.has_annotation else "NO"
        formats = ", ".join(str(f) for f in ds.formats) if ds.formats else "-"
        table.add_row(
            ds.sequence_name,
            str(ds.image_count),
            anno_status,
            formats,
        )

    CONSOLE.print(table)

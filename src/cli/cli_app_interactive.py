from pathlib import Path
import traceback
from collections.abc import Callable

import click
from InquirerPy import inquirer
from InquirerPy.base.control import Choice

from actions import (
    load_sequence_from_path,
    load_sequences,
    process_annotated_sequence,
    process_image,
    process_sequence,
    process_sequence_interval,
    render_sequence_table,
    resolve_dataset_root,
    save_detections_for_sequence,
    select_sequence_indices,
)
from .settings import CLISettings, SETTINGS_FILE

from dataset import SequenceDataset
from result_viewer import run_result_viewer


def _resolve_datasets_path(settings: CLISettings) -> Path | None:
    while True:
        valid_paths = settings.resolved_dataset_paths()
        invalid_paths = [
            path for path in settings.datasets_paths
            if settings.resolve_configured_dataset_path(path) is None
        ]

        for invalid in invalid_paths:
            click.echo(f"Configured dataset root is unavailable: {invalid}")

        if valid_paths:
            return None

        try:
            raw_selected = click.prompt(
                "Dataset root path or configured folder name (contains sequence directories)",
                type=str,
            )
        except (click.Abort, KeyboardInterrupt, EOFError):
            return None

        selected = resolve_dataset_root(Path(raw_selected))
        if selected is None:
            click.echo(
                f"Error: Could not resolve dataset root '{raw_selected}'. "
                "Use a valid path or configured folder name."
            )
            continue

        settings_entry = selected
        if selected.parent in settings.data_root_candidates():
            settings_entry = Path(selected.name)

        if settings_entry not in settings.datasets_paths and selected not in settings.datasets_paths:
            settings.datasets_paths.append(settings_entry)
        settings.save(SETTINGS_FILE)
        return None


def _clear_menu() -> None:
    click.clear()
    click.echo()


def _wait_for_menu_return() -> None:
    click.echo()
    try:
        click.prompt("Press Enter to return to the menu",
                     default="", show_default=False)
    except (click.Abort, KeyboardInterrupt, EOFError):
        return


def _select_dataset_root(settings: CLISettings) -> Path | None:
    _clear_menu()
    paths = settings.resolved_dataset_paths()
    if not paths:
        return None

    if len(paths) == 1:
        return paths[0]

    choices: list[Choice] = []
    name_width = max(len(path.name) for path in paths)
    for path in paths:
        choices.append(
            Choice(value=str(path), name=f"{path.name:<{name_width}} | {path}")
        )
    choices.append(Choice(value="__exit__", name="Exit"))

    try:
        selected = inquirer.select(  # type: ignore[attr-defined]
            message="Choose dataset root (Ctrl+C to exit):",
            choices=choices,
            cycle=True,
        ).execute()
    except (KeyboardInterrupt, EOFError):
        return None

    if selected == "__exit__":
        return None

    return Path(selected)


def _select_sequence(datasets: list[SequenceDataset]) -> SequenceDataset | None:
    _clear_menu()
    sequence_by_label: dict[str, SequenceDataset] = {}
    choices: list[Choice] = []

    for ds in datasets:
        base_name = ds.sequence_name
        label = base_name
        idx = 2
        while label in sequence_by_label:
            label = f"{base_name} ({idx})"
            idx += 1
        sequence_by_label[label] = ds
        choices.append(Choice(value=label, name=label))

    choices.append(Choice(value="__back__", name="Back"))
    render_sequence_table(datasets)

    while True:
        try:
            choice = inquirer.select(  # type: ignore[attr-defined]
                message="Choose sequence (Ctrl+C to go back):",
                choices=choices,
                cycle=True,
            ).execute()
            if choice == "__back__":
                return None
            return sequence_by_label[choice]
        except (KeyboardInterrupt, EOFError):
            return None


def _process_single_file_prompt(selected_ds: SequenceDataset) -> None:
    _clear_menu()
    while True:
        try:
            filename = click.prompt(
                f"Enter filename in sequence '{selected_ds.sequence_name}' (Ctrl+C to go back)",
                type=str,
            ).strip()
        except (click.Abort, KeyboardInterrupt, EOFError):
            return

        if not filename:
            click.echo("Filename cannot be empty.")
            continue

        sample_index = next(
            (idx for idx, sample in enumerate(selected_ds.samples)
             if sample.filename == filename),
            None,
        )
        if sample_index is None:
            click.echo(
                f"File '{filename}' was not found in sequence '{selected_ds.sequence_name}'.")
            continue

        loaded_sample = selected_ds[sample_index]
        click.echo(f"Processing image: {loaded_sample.filename}")
        detections, elapsed_ms = process_image(
            loaded_sample,
        )
        output_path = save_detections_for_sequence(selected_ds, detections)
        click.echo(
            f"Processed single file '{filename}' from sequence '{selected_ds.sequence_name}'."
        )
        click.echo(f"Total processing time: {elapsed_ms:.2f} ms.")
        click.echo(f"Saved annotations to: {output_path}")
        _wait_for_menu_return()
        return


def _process_interval_prompt(selected_ds: SequenceDataset) -> None:
    _clear_menu()
    try:
        interval = click.prompt(
            f"Enter n to process every nth image in sequence '{selected_ds.sequence_name}'",
            type=click.IntRange(min=1),
        )
    except (click.Abort, KeyboardInterrupt, EOFError):
        return

    def print_progress(position: int, total: int, sample) -> None:
        click.echo(f"Processing image {position}/{total}: {sample.filename}")

    result = process_sequence_interval(
        selected_ds,
        interval,
        progress_callback=print_progress,
    )

    click.echo(
        f"Processed {result.processed_count} images from sequence "
        f"'{selected_ds.sequence_name}' with interval {interval}."
    )
    if result.avg_elapsed_ms is not None:
        click.echo(
            f"Average total processing time: {result.avg_elapsed_ms:.2f} ms/image.")
    if result.output_path is not None:
        click.echo(f"Saved annotations to: {result.output_path}")
    _wait_for_menu_return()


def _process_annotated_prompt(selected_ds: SequenceDataset) -> None:
    _clear_menu()

    def print_progress(position: int, total: int, sample) -> None:
        click.echo(
            f"Processing annotated image {position}/{total}: {sample.filename}")

    result = process_annotated_sequence(
        selected_ds,
        progress_callback=print_progress,
    )

    click.echo(
        f"Processed {result.processed_count} annotated images from sequence "
        f"'{selected_ds.sequence_name}'."
    )
    if result.avg_elapsed_ms is not None:
        click.echo(
            f"Average total processing time: {result.avg_elapsed_ms:.2f} ms/image.")
    if result.output_path is not None:
        click.echo(f"Saved annotations to: {result.output_path}")
    _wait_for_menu_return()


def _view_single_file_prompt(selected_ds: SequenceDataset) -> None:
    _clear_menu()
    while True:
        try:
            filename = click.prompt(
                f"Enter filename in sequence '{selected_ds.sequence_name}' (Ctrl+C to go back)",
                type=str,
            ).strip()
        except (click.Abort, KeyboardInterrupt, EOFError):
            return

        if not filename:
            click.echo("Filename cannot be empty.")
            continue

        try:
            sample_indices = select_sequence_indices(
                selected_ds, filenames=[filename])
        except ValueError as exc:
            click.echo(str(exc))
            continue

        run_result_viewer(selected_ds, sample_indices)
        return


def _view_interval_prompt(selected_ds: SequenceDataset) -> None:
    _clear_menu()
    try:
        interval = click.prompt(
            f"Enter n to view every nth image in sequence '{selected_ds.sequence_name}'",
            type=click.IntRange(min=1),
        )
    except (click.Abort, KeyboardInterrupt, EOFError):
        return

    sample_indices = select_sequence_indices(selected_ds, interval=interval)
    run_result_viewer(selected_ds, sample_indices)


def _viewer_actions_menu(selected_ds: SequenceDataset) -> None:
    while True:
        _clear_menu()
        try:
            choice = inquirer.select(  # type: ignore[attr-defined]
                message=f"Selected dataset: {selected_ds.sequence_name}. Choose viewer input (Ctrl+C to go back):",
                choices=[
                    Choice("whole", "View whole sequence"),
                    Choice("interval", "View every nth image"),
                    Choice("annotated", "View annotated images"),
                    Choice("single", "View single file"),
                    Choice("back", "Back"),
                ],
                cycle=True,
            ).execute()
        except (KeyboardInterrupt, EOFError):
            return

        if choice == "whole":
            run_result_viewer(
                selected_ds,
                select_sequence_indices(selected_ds),
            )
            continue

        if choice == "interval":
            _view_interval_prompt(selected_ds)
            continue

        if choice == "annotated":
            run_result_viewer(
                selected_ds,
                select_sequence_indices(selected_ds, annotated_only=True),
            )
            continue

        if choice == "single":
            _view_single_file_prompt(selected_ds)
            continue

        if choice == "back":
            return


def _run_processing_step(step_name: str, callback: Callable[[], None]) -> bool:
    try:
        callback()
    except Exception as exc:
        click.echo(f"{step_name} failed: {exc}", err=True)
        click.echo("".join(traceback.format_exception(exc)), err=True)
        _wait_for_menu_return()
        return False
    return True


def _sequence_actions_menu(selected_ds: SequenceDataset) -> None:
    while True:
        _clear_menu()
        try:
            choice = inquirer.select(  # type: ignore[attr-defined]
                message=f"Selected dataset: {selected_ds.sequence_name}. Choose action (Ctrl+C to go back):",
                choices=[
                    Choice("whole", "Process whole sequence"),
                    Choice("interval", "Process every nth image"),
                    Choice("annotated", "Process annotated images"),
                    Choice("single", "Process single file"),
                    Choice("viewer", "View results"),
                    Choice("back", "Back"),
                ],
                cycle=True,
            ).execute()
        except (KeyboardInterrupt, EOFError):
            return

        if choice == "whole":
            result = None

            def process_whole_sequence() -> None:
                nonlocal result

                def print_progress(position: int, total: int, sample) -> None:
                    click.echo(
                        f"Processing image {position}/{total}: {sample.filename}")

                result = process_sequence(
                    selected_ds,
                    progress_callback=print_progress,
                )

            succeeded = _run_processing_step(
                "Processing whole sequence",
                process_whole_sequence,
            )
            if succeeded:
                click.echo(
                    f"Processed whole sequence '{selected_ds.sequence_name}'.")
                if result is not None and result.avg_elapsed_ms is not None:
                    click.echo(
                        f"Average total processing time: {result.avg_elapsed_ms:.2f} ms/image."
                    )
                if result is not None and result.output_path is not None:
                    click.echo(f"Saved annotations to: {result.output_path}")
                _wait_for_menu_return()
            continue

        if choice == "interval":
            _run_processing_step(
                "Processing every nth image",
                lambda: _process_interval_prompt(selected_ds),
            )
            continue

        if choice == "annotated":
            _run_processing_step(
                "Processing annotated images",
                lambda: _process_annotated_prompt(selected_ds),
            )
            continue

        if choice == "single":
            _run_processing_step(
                "Processing single file",
                lambda: _process_single_file_prompt(selected_ds),
            )
            continue

        if choice == "viewer":
            _viewer_actions_menu(selected_ds)
            continue

        if choice == "back":
            return


def main() -> None:
    settings = CLISettings().load(SETTINGS_FILE)
    click.echo(
        "You can change dataset paths in config/settings.json via 'datasets_paths'."
    )

    while True:
        _resolve_datasets_path(settings)
        datasets_path = _select_dataset_root(settings)
        if datasets_path is None:
            click.echo("Exiting...")
            return

        datasets = load_sequences(datasets_path)
        if not datasets:
            click.echo(f"No sequence datasets found in: {datasets_path}")
            continue

        while True:
            selected_ds = _select_sequence(datasets)
            if selected_ds is None:
                break

            full_ds = load_sequence_from_path(selected_ds.sequence_path)
            _sequence_actions_menu(full_ds)


if __name__ == "__main__":
    main()

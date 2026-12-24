from dataclasses import dataclass, field
from pathlib import Path
import json
import sys


SETTINGS_FILE = Path("./config/settings.json")


@dataclass
class CLISettings:
    datasets_paths: list[Path] = field(default_factory=list)
    data_root: Path | None = None
    output_dir: Path = Path("./output/annotations")
    log_level: str = "INFO"

    @property
    def datasets_path(self) -> Path | None:
        return self.datasets_paths[0] if self.datasets_paths else None

    @datasets_path.setter
    def datasets_path(self, value: Path | None) -> None:
        self.datasets_paths = [value] if value else []

    def load(self, settings_path: Path = SETTINGS_FILE) -> "CLISettings":
        settings_path.parent.mkdir(parents=True, exist_ok=True)

        if not settings_path.exists():
            self.save(settings_path)
            return self

        with open(settings_path, "r") as f:
            data = json.load(f)

        raw_paths = data.get("datasets_paths")
        if isinstance(raw_paths, list):
            parsed_paths = [
                Path(raw_path).expanduser()
                for raw_path in raw_paths
                if isinstance(raw_path, str) and raw_path.strip()
            ]
        else:
            raw_path = data.get("datasets_path")
            parsed_paths = [Path(raw_path).expanduser()] if raw_path else []

        unique_paths: list[Path] = []
        for path in parsed_paths:
            if path not in unique_paths:
                unique_paths.append(path)
        self.datasets_paths = unique_paths

        raw_data_root = data.get("data_root")
        self.data_root = (
            Path(raw_data_root).expanduser()
            if isinstance(raw_data_root, str) and raw_data_root.strip()
            else None
        )

        raw_log_level = data.get("log_level")
        self.log_level = (
            raw_log_level.strip().upper()
            if isinstance(raw_log_level, str) and raw_log_level.strip()
            else "INFO"
        )

        raw_output_dir = data.get("output_dir")
        self.output_dir = (
            Path(raw_output_dir).expanduser()
            if isinstance(raw_output_dir, str) and raw_output_dir.strip()
            else Path("./output/annotations")
        )
        return self

    def save(self, settings_path: Path = SETTINGS_FILE) -> None:
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "datasets_paths": [str(path.expanduser()) for path in self.datasets_paths],
            "log_level": self.log_level,
            "output_dir": str(self.output_dir.expanduser()),
        }
        if self.data_root is not None:
            payload["data_root"] = str(self.data_root.expanduser())

        with open(settings_path, "w") as f:
            json.dump(payload, f, indent=2)

    def data_root_candidates(self) -> list[Path]:
        candidates: list[Path] = []
        if self.data_root is not None:
            candidates.append(self.data_root.expanduser())

        if sys.platform == "darwin":
            candidates.append(Path("~/mnt/sodik/Data").expanduser())
        elif sys.platform.startswith("linux"):
            candidates.append(Path("/mnt/sodik/Data"))
        else:
            candidates.append(Path("~/mnt/sodik/Data").expanduser())

        unique_candidates: list[Path] = []
        for candidate in candidates:
            if candidate not in unique_candidates:
                unique_candidates.append(candidate)
        return unique_candidates

    def resolve_configured_dataset_path(self, dataset_entry: Path) -> Path | None:
        candidate = dataset_entry.expanduser()
        if candidate.exists() and candidate.is_dir():
            return candidate

        relative_candidate = candidate if not candidate.is_absolute() else Path(candidate.name)
        for data_root in self.data_root_candidates():
            rooted_candidate = data_root / relative_candidate
            if rooted_candidate.exists() and rooted_candidate.is_dir():
                return rooted_candidate

            named_candidate = data_root / candidate.name
            if named_candidate.exists() and named_candidate.is_dir():
                return named_candidate

        return None

    def resolved_dataset_paths(self) -> list[Path]:
        resolved_paths: list[Path] = []
        for dataset_entry in self.datasets_paths:
            resolved_path = self.resolve_configured_dataset_path(dataset_entry)
            if resolved_path is not None and resolved_path not in resolved_paths:
                resolved_paths.append(resolved_path)
        return resolved_paths

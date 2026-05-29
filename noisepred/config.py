from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def data_raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def data_processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def models_dir(self) -> Path:
        return self.artifacts / "models"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.artifacts / "figures"


def default_paths() -> ProjectPaths:
    return ProjectPaths(root=Path(__file__).resolve().parents[1])

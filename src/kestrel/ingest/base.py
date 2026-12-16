"""Abstract IngestAdapter interface for MRI archives and raw k-space formats."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kestrel.storage.base import TensorSpec, TensorStore


@dataclass(frozen=True)
class ScanRecord:
    scan_key: str                            # unique ledger key, e.g. "center01/sub042/flow4d"
    study_id: str
    series_id: str
    modality: str
    filename: str
    source_uri: str                          # local path, Synapse ID, XNAT URL, etc.
    site: str | None = None
    scanner_vendor: str | None = None        # Siemens / GE / Philips / UIH
    field_strength_t: float | None = None    # 1.5, 3.0, 5.0
    extra: dict[str, Any] = field(default_factory=dict)


class IngestAdapter(ABC):
    name: str = "base"

    def authenticate(
        self,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
    ) -> None:
        """Optional auth hook for remote archives (Synapse, XNAT, Orthanc)."""

    @abstractmethod
    def discover(
        self,
        root: str | Path,
        modality: str | None = None,
        filename_like: str | None = None,
        limit: int = 200,
    ) -> list[ScanRecord]:
        """List available scans matching the query."""

    @abstractmethod
    def ingest_to_store(
        self,
        record: ScanRecord,
        store: TensorStore,
        axes: tuple[str, ...] | None = None,
        chunk_axes: dict[str, int] | None = None,
    ) -> TensorSpec:
        """Read raw k-space from record and write it into a TensorStore."""


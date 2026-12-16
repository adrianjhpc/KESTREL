"""Local filesystem ingest adapter for .npy, .npz, and HDF5/MATLAB v7.3 k-space files."""
from __future__ import annotations

import fnmatch
from pathlib import Path

import numpy as np

from kestrel.storage.base import TensorSpec, TensorStore
from .base import IngestAdapter, ScanRecord


def _default_axes(ndim: int) -> tuple[str, ...]:
    presets = {
        3: ("coil", "ky", "kx"),
        4: ("coil", "kz", "ky", "kx"),
        5: ("phase", "coil", "kz", "ky", "kx"),
        6: ("venc", "phase", "coil", "kz", "ky", "kx"),
    }
    return presets.get(ndim, tuple(f"dim{i}" for i in range(ndim)))


def _resolve_chunks(
    shape: tuple[int, ...], axes: tuple[str, ...], chunk_axes: dict[str, int] | None
) -> tuple[int, ...]:
    overrides = chunk_axes or {}
    return tuple(min(dim, int(overrides.get(ax, dim))) for dim, ax in zip(shape, axes))


class LocalIngestAdapter(IngestAdapter):
    name = "local"

    def discover(
        self,
        root: str | Path,
        modality: str = "cartesian_3d",
        filename_like: str | None = None,
        limit: int = 200,
    ) -> list[ScanRecord]:
        root_p = Path(root)
        pattern = filename_like or "*"
        records: list[ScanRecord] = []
        for p in sorted(root_p.rglob("*")):
            if not p.is_file() or not fnmatch.fnmatch(p.name, pattern):
                continue
            rel = p.relative_to(root_p)
            study = rel.parent.as_posix() if rel.parent != Path(".") else "local"
            series = p.stem
            records.append(
                ScanRecord(
                    scan_key=f"{study}/{series}",
                    study_id=study,
                    series_id=series,
                    modality=modality,
                    filename=p.name,
                    source_uri=str(p.resolve()),
                )
            )
            if len(records) >= limit:
                break
        return records

    def ingest_to_store(
        self,
        record: ScanRecord,
        store: TensorStore,
        axes: tuple[str, ...] | None = None,
        chunk_axes: dict[str, int] | None = None,
    ) -> TensorSpec:
        path = Path(record.source_uri)
        if path.suffix == ".npy":
            arr = np.load(path)
        elif path.suffix == ".npz":
            z = np.load(path)
            arr = z["kspace"] if "kspace" in z else z[z.files[0]]
        elif path.suffix in (".h5", ".hdf5", ".mat"):
            import h5py
            with h5py.File(path, "r") as f:
                key = next(k for k in ("kspace", "kdata", *f.keys()) if k in f)
                raw = f[key][:]
                if raw.dtype.names and {"real", "imag"}.issubset(raw.dtype.names):
                    arr = (raw["real"] + 1j * raw["imag"]).astype(np.complex64)
                else:
                    arr = np.asarray(raw)
        else:
            raise ValueError(f"Unsupported local k-space format: {path.suffix}")

        ax_names = tuple(axes) if axes else _default_axes(arr.ndim)
        chunks = _resolve_chunks(arr.shape, ax_names, chunk_axes)
        spec = TensorSpec(
            shape=arr.shape,
            chunk_shape=chunks,
            axes=ax_names,
            dtype=str(arr.dtype),
            metadata={"scan_key": record.scan_key, "source_uri": record.source_uri},
        )
        store.create(spec)
        # Stream along axis 0 to keep memory bounded
        rest = (slice(None),) * (arr.ndim - 1)
        for i in range(arr.shape[0]):
            store.write_region((i, *rest), arr[i])
        return spec


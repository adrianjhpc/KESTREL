"""POSIX filesystem N-D TensorStore backed by chunked HDF5 (h5py)."""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from .base import SliceTuple, TensorSpec, TensorStore


class H5PosixStore(TensorStore):
    backend_name = "h5-posix"

    def __init__(
        self,
        root_path: str | Path,
        spec: TensorSpec | None = None,
        rdcc_nbytes: int | None = None,
        rdcc_nslots: int | None = None,
    ) -> None:
        super().__init__(spec=spec)
        self.root = Path(root_path)
        self._file = None
        self._dset = None
        # Default to 64 MiB chunk cache (or override via env/arg) for fair POSIX comparisons
        self._rdcc_nbytes = (
            rdcc_nbytes
            if rdcc_nbytes is not None
            else int(os.environ.get("KESTREL_H5_RDCC_NBYTES", 64 * 1024 * 1024))
        )
        self._rdcc_nslots = (
            rdcc_nslots
            if rdcc_nslots is not None
            else int(os.environ.get("KESTREL_H5_RDCC_NSLOTS", 8191))
        )

    @property
    def _h5_path(self) -> Path:
        return self.root / "tensor.h5"

    def _open_file(self, mode: str):
        import h5py

        return h5py.File(
            self._h5_path,
            mode,
            rdcc_nbytes=self._rdcc_nbytes,
            rdcc_nslots=self._rdcc_nslots,
        )

    def create(self, spec: TensorSpec) -> None:
        self._spec = spec
        self.root.mkdir(parents=True, exist_ok=True)
        self._file = self._open_file("w")
        self._file.attrs["kestrel_spec"] = json.dumps(asdict(spec))
        self._dset = self._file.create_dataset(
            "tensor",
            shape=spec.shape,
            chunks=spec.chunk_shape,
            dtype=spec.dtype,
            compression=spec.compression,
        )

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        h5_mode = "r" if mode == "r" else ("w" if mode == "w" else "r+")
        self._file = self._open_file(h5_mode)
        if self._spec is None and "kestrel_spec" in self._file.attrs:
            raw = json.loads(self._file.attrs["kestrel_spec"])
            raw["shape"] = tuple(raw["shape"])
            raw["chunk_shape"] = tuple(raw["chunk_shape"])
            raw["axes"] = tuple(raw["axes"])
            self._spec = TensorSpec(**raw)
        self._dset = self._file["tensor"]

    def close(self) -> None:
        if self._file is not None:
            t0 = time.perf_counter()
            self._file.flush()
            self._file.close()
            if self._stats.bytes_written > 0:
                if os.environ.get("KESTREL_POSIX_FSYNC", "1") == "1" and self._h5_path.exists():
                    fd = os.open(self._h5_path, os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                self._stats.write_time_s += time.perf_counter() - t0
        self._file = None
        self._dset = None

    def destroy(self) -> None:
        self.close()
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)

    def write_region(self, region: SliceTuple, data: np.ndarray) -> None:
        if self._dset is None:
            self.open(mode="a")
        t0 = time.perf_counter()
        self._dset[region] = data
        self._stats.write_time_s += time.perf_counter() - t0
        self._stats.bytes_written += int(data.nbytes)

    def read_region(self, region: SliceTuple) -> np.ndarray:
        if self._dset is None:
            self.open(mode="r")
        t0 = time.perf_counter()
        out = np.asarray(self._dset[region])
        self._stats.read_time_s += time.perf_counter() - t0
        self._stats.bytes_read += int(out.nbytes)
        return out

    def read_patches(self, regions: Sequence[SliceTuple]) -> list[np.ndarray]:
        return [self.read_region(r) for r in regions]


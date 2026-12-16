"""POSIX filesystem N-D TensorStore (Lustre / GPFS / local NVMe) supporting Zarr v2 & v3."""
from __future__ import annotations

import inspect
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from .base import SliceTuple, TensorSpec, TensorStore


def _open_zarr_array(zpath: Path, mode: str, spec: TensorSpec | None = None):
    import zarr

    if hasattr(zarr, "DirectoryStore"):
        store = zarr.DirectoryStore(str(zpath))
        if mode == "w":
            assert spec is not None
            return zarr.open_array(
                store=store,
                mode="w",
                shape=spec.shape,
                chunks=spec.chunk_shape,
                dtype=spec.dtype,
                compressor=None,
            )
        return zarr.open_array(store=store, mode=mode)

    from zarr.storage import LocalStore

    store = LocalStore(str(zpath))
    if mode == "w":
        assert spec is not None
        if hasattr(zarr, "create_array"):
            params = inspect.signature(zarr.create_array).parameters
            kwargs = {
                "store": store,
                "shape": spec.shape,
                "chunks": spec.chunk_shape,
                "dtype": spec.dtype,
            }
            if "compressors" in params:
                kwargs["compressors"] = None
            elif "compressor" in params:
                kwargs["compressor"] = None
            if "overwrite" in params:
                kwargs["overwrite"] = True
            return zarr.create_array(**kwargs)

        params = inspect.signature(zarr.open_array).parameters
        kwargs = {
            "store": store,
            "mode": "w",
            "shape": spec.shape,
            "chunks": spec.chunk_shape,
            "dtype": spec.dtype,
        }
        if "compressor" in params:
            kwargs["compressor"] = None
        return zarr.open_array(**kwargs)

    return zarr.open_array(store=store, mode=mode)


class ZarrPosixStore(TensorStore):
    backend_name = "zarr-posix"

    def __init__(self, root_path: str | Path, spec: TensorSpec | None = None) -> None:
        super().__init__(spec=spec)
        self.root = Path(root_path)
        self._arr = None

    @property
    def _meta_file(self) -> Path:
        return self.root / "kestrel_spec.json"

    def create(self, spec: TensorSpec) -> None:
        self._spec = spec
        self.root.mkdir(parents=True, exist_ok=True)
        self._meta_file.write_text(json.dumps(asdict(spec), indent=2))
        try:
            self._arr = _open_zarr_array(self.root / "tensor.zarr", mode="w", spec=spec)
        except ImportError:
            mm_path = self.root / "tensor.npy"
            mm = np.lib.format.open_memmap(mm_path, mode="w+", dtype=spec.dtype, shape=spec.shape)
            mm.flush()
            self._arr = mm

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        if self._spec is None and self._meta_file.exists():
            raw = json.loads(self._meta_file.read_text())
            raw["shape"] = tuple(raw["shape"])
            raw["chunk_shape"] = tuple(raw["chunk_shape"])
            raw["axes"] = tuple(raw["axes"])
            self._spec = TensorSpec(**raw)
        zpath = self.root / "tensor.zarr"
        if zpath.exists():
            self._arr = _open_zarr_array(zpath, mode=mode)
        else:
            mm_mode = "r" if mode == "r" else "r+"
            self._arr = np.load(self.root / "tensor.npy", mmap_mode=mm_mode)

    def close(self) -> None:
        if hasattr(self._arr, "flush"):
            self._arr.flush()
        self._arr = None

    def destroy(self) -> None:
        self.close()
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)

    def write_region(self, region: SliceTuple, data: np.ndarray) -> None:
        if self._arr is None:
            self.open(mode="a")
        t0 = time.perf_counter()
        self._arr[region] = data
        self._stats.write_time_s += time.perf_counter() - t0
        self._stats.bytes_written += int(data.nbytes)

    def read_region(self, region: SliceTuple) -> np.ndarray:
        if self._arr is None:
            self.open(mode="r")
        t0 = time.perf_counter()
        out = np.asarray(self._arr[region])
        self._stats.read_time_s += time.perf_counter() - t0
        self._stats.bytes_read += int(out.nbytes)
        return out

    def read_patches(self, regions: Sequence[SliceTuple]) -> list[np.ndarray]:
        return [self.read_region(r) for r in regions]


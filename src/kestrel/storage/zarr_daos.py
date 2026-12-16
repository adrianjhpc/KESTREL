"""Zarr-on-DAOS N-D TensorStore backed by zarr_daos.libdaos_store.DAOSArrayStore."""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from .base import SliceTuple, TensorSpec, TensorStore


def _ensure_external_zarr_daos() -> None:
    for var in ("KESTREL_ZARR_DAOS_PATH", "OSTRICH_ZARR_DAOS_PATH", "OSPREY_ZARR_DAOS_PATH"):
        ext = os.environ.get(var)
        if ext and Path(ext).exists() and ext not in sys.path:
            sys.path.insert(0, ext)


def _load_daos_array_store():
    _ensure_external_zarr_daos()
    try:
        from zarr_daos.libdaos_store import DAOSArrayStore
        return DAOSArrayStore
    except ImportError as exc:
        raise ImportError(
            "ZarrDaosStore requires zarr-DAOS. "
            "Install zarr-DAOS or set KESTREL_ZARR_DAOS_PATH=/path/to/zarr-DAOS."
        ) from exc


def _open_zarr_daos_array(store, mode: str, spec: TensorSpec | None = None):
    import zarr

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


class ZarrDaosStore(TensorStore):
    backend_name = "zarr-daos"

    def __init__(
        self,
        pool: str,
        cont: str,
        prefix: str = "kestrel_zarr",
        spec: TensorSpec | None = None,
    ) -> None:
        super().__init__(spec=spec)
        self.pool = pool
        self.cont = cont
        self.prefix = prefix
        self._store = None
        self._arr = None

    def _init_daos_store(self, read_only: bool) -> None:
        DAOSArrayStore = _load_daos_array_store()
        self._store = DAOSArrayStore(
            pool=self.pool,
            cont=self.cont,
            prefix=self.prefix,
            read_only=read_only,
        )
        if hasattr(self._store, "_ensure_open_sync"):
            self._store._ensure_open_sync()

    def create(self, spec: TensorSpec) -> None:
        self._spec = spec
        self._init_daos_store(read_only=False)
        self._arr = _open_zarr_daos_array(self._store, mode="w", spec=spec)
        self._arr.attrs["kestrel_spec"] = json.dumps(asdict(spec))

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        self._init_daos_store(read_only=(mode == "r"))
        self._arr = _open_zarr_daos_array(self._store, mode=mode, spec=self._spec)
        if self._spec is None and "kestrel_spec" in self._arr.attrs:
            raw = json.loads(self._arr.attrs["kestrel_spec"])
            raw["shape"] = tuple(raw["shape"])
            raw["chunk_shape"] = tuple(raw["chunk_shape"])
            raw["axes"] = tuple(raw["axes"])
            self._spec = TensorSpec(**raw)

    def close(self) -> None:
        self._arr = None
        if self._store is not None and hasattr(self._store, "close"):
            self._store.close()
        self._store = None

    def destroy(self) -> None:
        self.close()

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


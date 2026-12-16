"""Direct libdaos chunked N-D TensorStore adapter."""
from __future__ import annotations

import time
from typing import Literal, Sequence

import numpy as np

from .base import SliceTuple, TensorSpec, TensorStore, normalize_bounds


class RawDaosStore(TensorStore):
    backend_name = "raw-daos"

    def __init__(
        self,
        pool: str,
        cont: str,
        prefix: str = "kestrel_nd",
        spec: TensorSpec | None = None,
        oclass: str | None = None,
    ) -> None:
        super().__init__(spec=spec)
        self.pool = pool
        self.cont = cont
        self.prefix = prefix
        self.oclass = oclass
        self._tensor = None

    def _load_impl(self):
        from kestrel.storage.daos_raw_backend import DAOSRawTensor
        return DAOSRawTensor

    def create(self, spec: TensorSpec) -> None:
        self._spec = spec
        cls = self._load_impl()
        self._tensor = cls(
            pool=self.pool,
            cont=self.cont,
            prefix=self.prefix,
            tile_shape=spec.chunk_shape,
            read_only=False,
            oclass=self.oclass,
        )

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        if self._spec is None:
            raise RuntimeError("RawDaosStore requires a TensorSpec to open.")
        cls = self._load_impl()
        self._tensor = cls(
            pool=self.pool,
            cont=self.cont,
            prefix=self.prefix,
            tile_shape=self._spec.chunk_shape,
            read_only=(mode == "r"),
            oclass=self.oclass,
        )

    def close(self) -> None:
        if self._tensor is not None:
            self._tensor.close()
            self._tensor = None

    def destroy(self) -> None:
        self.close()

    def write_region(self, region: SliceTuple, data: np.ndarray) -> None:
        if self._tensor is None:
            self.open(mode="a")
        bounds, squeeze_axes = normalize_bounds(self.spec.shape, region)
        arr = np.asarray(data, dtype=self.spec.dtype)
        for ax in squeeze_axes:
            arr = np.expand_dims(arr, axis=ax)
        t0 = time.perf_counter()
        self._tensor.write_bounds(self.spec.shape, bounds, arr)
        self._stats.write_time_s += time.perf_counter() - t0
        self._stats.bytes_written += int(arr.nbytes)

    def read_region(self, region: SliceTuple) -> np.ndarray:
        return self.read_patches([region])[0]

    def read_patches(self, regions: Sequence[SliceTuple]) -> list[np.ndarray]:
        if self._tensor is None:
            self.open(mode="r")
        parsed = [normalize_bounds(self.spec.shape, r) for r in regions]
        bounds_list = [b for b, _ in parsed]
        t0 = time.perf_counter()
        raw_out = self._tensor.read_patches(
            self.spec.shape, bounds_list, dtype=np.dtype(self.spec.dtype)
        )
        self._stats.read_time_s += time.perf_counter() - t0
        results = []
        for arr, (_, squeeze_axes) in zip(raw_out, parsed):
            if squeeze_axes:
                arr = np.squeeze(arr, axis=squeeze_axes)
            self._stats.bytes_read += int(arr.nbytes)
            results.append(arr)
        return results


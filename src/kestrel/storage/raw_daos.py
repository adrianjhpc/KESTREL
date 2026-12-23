"""Direct libdaos chunked N-D TensorStore adapter."""
from __future__ import annotations

from dataclasses import asdict
import time
from typing import Iterator, Literal, Sequence

import numpy as np

from .base import SliceTuple, TensorSpec, TensorStore, normalize_bounds


def _spec_from_meta(meta: dict) -> TensorSpec:
    raw = dict(meta)
    raw["shape"] = tuple(raw["shape"])
    raw["chunk_shape"] = tuple(raw["chunk_shape"])
    raw["axes"] = tuple(raw["axes"])
    return TensorSpec(**raw)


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
        # Pre-warm backend module import outside timed open()/create() calls
        try:
            self._load_impl()
        except Exception:
            pass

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
        if hasattr(self._tensor, "write_metadata"):
            self._tensor.write_metadata(asdict(spec))

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        cls = self._load_impl()
        self._tensor = cls(
            pool=self.pool,
            cont=self.cont,
            prefix=self.prefix,
            tile_shape=self._spec.chunk_shape if self._spec is not None else None,
            read_only=(mode == "r"),
            oclass=self.oclass,
        )
        if self._spec is None:
            meta = self._tensor.read_metadata() if hasattr(self._tensor, "read_metadata") else None
            if meta is None:
                self.close()
                raise RuntimeError(
                    "RawDaosStore could not load TensorSpec from DAOS metadata (and none was provided)."
                )
            self._spec = _spec_from_meta(meta)
            self._tensor.set_tile_shape(self._spec.chunk_shape)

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

    def iter_read_regions(
        self,
        regions: Sequence[SliceTuple],
        *,
        max_inflight: int = 12,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Stream regions continuously via DAOSRawTensor.iter_read_patches()."""
        if self._tensor is None:
            self.open(mode="r")
        parsed = [normalize_bounds(self.spec.shape, r) for r in regions]
        bounds_list = [b for b, _ in parsed]
        t0 = time.perf_counter()
        try:
            for idx, arr in self._tensor.iter_read_patches(
                self.spec.shape,
                bounds_list,
                dtype=np.dtype(self.spec.dtype),
                max_inflight_outputs=max_inflight,
            ):
                squeeze_axes = parsed[idx][1]
                if squeeze_axes:
                    arr = np.squeeze(arr, axis=squeeze_axes)
                self._stats.bytes_read += int(arr.nbytes)
                yield idx, arr
                arr = None
        finally:
            self._stats.read_time_s += time.perf_counter() - t0

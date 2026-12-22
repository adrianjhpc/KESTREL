"""Backend-agnostic N-D TensorStore interface for HPC MRI."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

SliceTuple = tuple[slice | int, ...]


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    axes: tuple[str, ...]
    dtype: str = "complex64"
    compression: str | None = None
    affine: list[list[float]] | None = None
    mri_header: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (len(self.shape) == len(self.chunk_shape) == len(self.axes)):
            raise ValueError("shape, chunk_shape, and axes must have the same length.")

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize

    @property
    def gib(self) -> float:
        return self.nbytes / (1024**3)

    def axis_index(self, name: str) -> int:
        return self.axes.index(name)


@dataclass
class StoreStats:
    backend: str
    bytes_written: int = 0
    bytes_read: int = 0
    write_time_s: float = 0.0
    read_time_s: float = 0.0
    retries: int = 0

    @property
    def mib_written(self) -> float:
        return self.bytes_written / (1024**2)

    @property
    def mib_read(self) -> float:
        return self.bytes_read / (1024**2)

    @property
    def write_mib_s(self) -> float:
        return self.mib_written / self.write_time_s if self.write_time_s > 0 else 0.0

    @property
    def read_mib_s(self) -> float:
        return self.mib_read / self.read_time_s if self.read_time_s > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "mib_written": round(self.mib_written, 3),
            "mib_read": round(self.mib_read, 3),
            "write_time_s": round(self.write_time_s, 4),
            "read_time_s": round(self.read_time_s, 4),
            "write_mib_s": round(self.write_mib_s, 2),
            "read_mib_s": round(self.read_mib_s, 2),
            "retries": self.retries,
        }

    @classmethod
    def merge(cls, stats_list: Sequence[StoreStats]) -> StoreStats:
        backend = stats_list[0].backend if stats_list else "unknown"
        return cls(
            backend=backend,
            bytes_written=sum(s.bytes_written for s in stats_list),
            bytes_read=sum(s.bytes_read for s in stats_list),
            write_time_s=sum(s.write_time_s for s in stats_list),
            read_time_s=sum(s.read_time_s for s in stats_list),
            retries=sum(s.retries for s in stats_list),
        )


def normalize_bounds(
    shape: tuple[int, ...], region: SliceTuple
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Convert an N-D slice/int tuple into (start, stop) bounds and squeezed axes."""
    if len(region) != len(shape):
        raise ValueError(f"Expected {len(shape)} indices, got {len(region)}.")
    bounds: list[tuple[int, int]] = []
    squeeze_axes: list[int] = []
    for ax, (idx, dim) in enumerate(zip(region, shape)):
        if isinstance(idx, int):
            i = idx + dim if idx < 0 else idx
            bounds.append((i, i + 1))
            squeeze_axes.append(ax)
        elif isinstance(idx, slice):
            start, stop, step = idx.indices(dim)
            if step != 1:
                raise ValueError("Strided slices (step != 1) are not supported.")
            bounds.append((start, stop))
        else:
            raise TypeError(f"Unsupported index type: {type(idx)}")
    return tuple(bounds), tuple(squeeze_axes)


class TensorStore(ABC):
    backend_name: str = "base"

    def __init__(self, spec: TensorSpec | None = None) -> None:
        self._spec = spec
        self._stats = StoreStats(backend=self.backend_name)

    @property
    def spec(self) -> TensorSpec:
        if self._spec is None:
            raise RuntimeError("TensorStore has not been created or opened yet.")
        return self._spec

    @property
    def stats(self) -> StoreStats:
        return self._stats

    @abstractmethod
    def create(self, spec: TensorSpec) -> None: ...

    @abstractmethod
    def open(self, mode: Literal["r", "w", "a"] = "r") -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def destroy(self) -> None: ...

    @abstractmethod
    def write_region(self, region: SliceTuple, data: np.ndarray) -> None: ...

    @abstractmethod
    def read_region(self, region: SliceTuple) -> np.ndarray: ...

    @abstractmethod
    def read_patches(self, regions: Sequence[SliceTuple]) -> list[np.ndarray]: ...

    def read_by_axes(self, **axis_slices: slice | int) -> np.ndarray:
        region = tuple(axis_slices.get(ax, slice(None)) for ax in self.spec.axes)
        return self.read_region(region)

    def __enter__(self) -> TensorStore:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


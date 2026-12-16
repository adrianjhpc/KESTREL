"""Pluggable MRI reconstruction solver interface and baseline solvers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

SPATIAL_K_AXES = ("kz", "ky", "kx")


def centered_ifftn(kspace: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(kspace, axes=axes), axes=axes, norm="ortho"),
        axes=axes,
    )


class ReconSolver(ABC):
    name: str = "base"
    output_dtype: str = "complex64"

    @abstractmethod
    def reconstruct(
        self,
        kspace: np.ndarray,
        axes: tuple[str, ...],
        csm: np.ndarray | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        """Reconstruct a k-space block and return (image, output_axes)."""


class RssIfftSolver(ReconSolver):
    """Zero-filled N-D IFFT with Root-Sum-of-Squares coil combination."""

    name = "rss_ifft"
    output_dtype = "float32"

    def reconstruct(
        self,
        kspace: np.ndarray,
        axes: tuple[str, ...],
        csm: np.ndarray | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        sp_idx = tuple(i for i, ax in enumerate(axes) if ax in SPATIAL_K_AXES)
        img = centered_ifftn(kspace, axes=sp_idx)
        out_axes = tuple(ax.lstrip("k") if ax in SPATIAL_K_AXES else ax for ax in axes)
        if "coil" in out_axes:
            c_ax = out_axes.index("coil")
            img = np.sqrt(np.sum(np.abs(img) ** 2, axis=c_ax)).astype(np.float32)
            out_axes = tuple(ax for ax in out_axes if ax != "coil")
        else:
            img = np.abs(img).astype(np.float32)
        return img, out_axes


class CsmIfftSolver(ReconSolver):
    """Phase-preserving N-D IFFT with sensitivity-weighted coil combination (for 4D Flow / phase MRI)."""

    name = "csm_ifft"
    output_dtype = "complex64"

    def reconstruct(
        self,
        kspace: np.ndarray,
        axes: tuple[str, ...],
        csm: np.ndarray | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        sp_idx = tuple(i for i, ax in enumerate(axes) if ax in SPATIAL_K_AXES)
        img = centered_ifftn(kspace, axes=sp_idx)
        out_axes = tuple(ax.lstrip("k") if ax in SPATIAL_K_AXES else ax for ax in axes)
        if "coil" in out_axes:
            c_ax = out_axes.index("coil")
            if csm is None:
                raise ValueError("csm_ifft requires coil sensitivity maps (csm).")
            img = np.sum(np.conj(csm) * img, axis=c_ax).astype(np.complex64)
            out_axes = tuple(ax for ax in out_axes if ax != "coil")
        else:
            img = img.astype(np.complex64)
        return img, out_axes


_SOLVERS: dict[str, type[ReconSolver]] = {
    RssIfftSolver.name: RssIfftSolver,
    CsmIfftSolver.name: CsmIfftSolver,
}


def register_solver(cls: type[ReconSolver]) -> type[ReconSolver]:
    _SOLVERS[cls.name] = cls
    return cls


def get_solver(name: str) -> ReconSolver:
    if name not in _SOLVERS:
        raise KeyError(f"Unknown solver '{name}'. Available: {sorted(_SOLVERS)}")
    return _SOLVERS[name]()


def list_solvers() -> list[str]:
    return sorted(_SOLVERS)


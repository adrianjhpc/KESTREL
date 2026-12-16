"""Stage 0: Calibration and coil sensitivity map (CSM) estimation."""
from __future__ import annotations

import numpy as np

from kestrel.config import MRIProfile
from kestrel.solvers.base import SPATIAL_K_AXES, centered_ifftn
from kestrel.storage.base import TensorSpec, TensorStore


def _hann_window_nd(shape: tuple[int, ...]) -> np.ndarray:
    win = np.ones(shape, dtype=np.float32)
    for ax, n in enumerate(shape):
        w = np.hanning(n).astype(np.float32)
        view = [1] * len(shape)
        view[ax] = n
        win *= w.reshape(view)
    return win


def run_stage0_prep(
    kspace_store: TensorStore,
    csm_store: TensorStore,
    prof: MRIProfile,
) -> TensorSpec | None:
    """Compute coil sensitivity maps from kspace_store and write to csm_store."""
    spec = kspace_store.spec
    if "coil" not in spec.axes:
        return None

    # Read a single calibration block (index 0 along any non-coil, non-spatial axes)
    region = tuple(
        slice(None) if (ax == "coil" or ax in SPATIAL_K_AXES) else 0
        for ax in spec.axes
    )
    cal_k = kspace_store.read_region(region)
    cal_axes = tuple(ax for ax in spec.axes if ax == "coil" or ax in SPATIAL_K_AXES)
    sp_idx = tuple(i for i, ax in enumerate(cal_axes) if ax in SPATIAL_K_AXES)
    coil_idx = cal_axes.index("coil")

    # Apply low-pass Hann window across spatial k-space for smooth sensitivity maps
    sp_shape = tuple(cal_k.shape[i] for i in sp_idx)
    win = _hann_window_nd(sp_shape)
    win_view = [cal_k.shape[i] if i in sp_idx else 1 for i in range(cal_k.ndim)]
    low_res = centered_ifftn(cal_k * win.reshape(win_view), axes=sp_idx)

    rss = np.sqrt(np.sum(np.abs(low_res) ** 2, axis=coil_idx, keepdims=True)) + 1e-8
    csm = (low_res / rss).astype(np.complex64)

    out_axes = tuple(ax.lstrip("k") if ax in SPATIAL_K_AXES else ax for ax in cal_axes)
    csm_spec = TensorSpec(
        shape=csm.shape,
        chunk_shape=csm.shape,
        axes=out_axes,
        dtype="complex64",
        metadata={"source": "stage0_lowres_csm", "profile": prof.name},
    )
    csm_store.create(csm_spec)
    csm_store.write_region((slice(None),) * csm.ndim, csm)
    return csm_spec


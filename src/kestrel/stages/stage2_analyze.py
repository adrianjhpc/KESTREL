"""Stage 2: Post-reconstruction QA metrics and summary reporting."""
from __future__ import annotations

from typing import Any

import numpy as np

from kestrel.storage.base import TensorStore


def run_stage2_analyze(
    recon_store: TensorStore,
    reference: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute QA metrics over the reconstructed tensor."""
    spec = recon_store.spec
    vol = recon_store.read_region((slice(None),) * spec.ndim)
    mag = np.abs(vol).astype(np.float64)

    metrics: dict[str, Any] = {
        "shape": list(spec.shape),
        "axes": list(spec.axes),
        "dtype": spec.dtype,
        "min_mag": float(mag.min()),
        "max_mag": float(mag.max()),
        "mean_mag": float(mag.mean()),
        "is_complex": bool(np.iscomplexobj(vol)),
    }

    if reference is not None:
        ref_mag = np.abs(reference).astype(np.float64)
        diff = mag - ref_mag
        nrmse = float(np.linalg.norm(diff) / (np.linalg.norm(ref_mag) + 1e-12))
        mse = float(np.mean(diff ** 2))
        peak = float(ref_mag.max()) or 1.0
        psnr = float(20.0 * np.log10(peak / np.sqrt(mse + 1e-12)))
        metrics["nrmse"] = nrmse
        metrics["psnr_db"] = psnr

    return metrics


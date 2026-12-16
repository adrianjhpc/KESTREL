"""Stage 1: Streaming N-D MRI reconstruction."""
from __future__ import annotations

import itertools

from kestrel.config import MRIProfile
from kestrel.solvers.base import SPATIAL_K_AXES, get_solver
from kestrel.storage.base import TensorSpec, TensorStore


def run_stage1_recon(
    kspace_store: TensorStore,
    recon_store: TensorStore,
    prof: MRIProfile,
    csm_store: TensorStore | None = None,
    solver_name: str | None = None,
) -> TensorSpec:
    """Stream outer-axis blocks from kspace_store, reconstruct, and write to recon_store."""
    kspec = kspace_store.spec
    solver = get_solver(solver_name or str(prof.stage1.get("solver", "rss_ifft")))

    csm = None
    if csm_store is not None:
        csm = csm_store.read_region((slice(None),) * csm_store.spec.ndim)

    inner_axes = tuple(ax for ax in kspec.axes if ax == "coil" or ax in SPATIAL_K_AXES)
    outer_indices = [i for i, ax in enumerate(kspec.axes) if ax not in inner_axes]
    outer_axes = tuple(kspec.axes[i] for i in outer_indices)
    outer_shape = tuple(kspec.shape[i] for i in outer_indices)

    out_inner_axes = tuple(
        ax.lstrip("k") for ax in inner_axes if ax != "coil"
    )
    out_inner_shape = tuple(
        kspec.shape[kspec.axis_index(ax)] for ax in inner_axes if ax != "coil"
    )
    full_out_axes = outer_axes + out_inner_axes
    full_out_shape = outer_shape + out_inner_shape
    chunk_shape = (1,) * len(outer_axes) + out_inner_shape

    recon_spec = TensorSpec(
        shape=full_out_shape,
        chunk_shape=chunk_shape,
        axes=full_out_axes,
        dtype=solver.output_dtype,
        affine=kspec.affine,
        mri_header=kspec.mri_header,
        metadata={"solver": solver.name, "profile": prof.name},
    )
    recon_store.create(recon_spec)

    if not outer_indices:
        kblock = kspace_store.read_region((slice(None),) * kspec.ndim)
        img, _ = solver.reconstruct(kblock, inner_axes, csm=csm)
        recon_store.write_region((slice(None),) * img.ndim, img)
        return recon_spec

    rest_out = (slice(None),) * len(out_inner_axes)
    for idx_tuple in itertools.product(*(range(n) for n in outer_shape)):
        idx_map = dict(zip(outer_indices, idx_tuple))
        region = tuple(idx_map.get(i, slice(None)) for i in range(kspec.ndim))
        kblock = kspace_store.read_region(region)
        img, _ = solver.reconstruct(kblock, inner_axes, csm=csm)
        recon_store.write_region((*idx_tuple, *rest_out), img)

    return recon_spec


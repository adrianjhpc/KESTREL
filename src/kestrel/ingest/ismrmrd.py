"""ISMRMRD (.h5) ingest adapter for Cartesian multi-coil MRI datasets (OCMR, mridata, etc.)."""
from __future__ import annotations

import fnmatch
from pathlib import Path

import numpy as np

from kestrel.storage.base import TensorSpec, TensorStore
from .base import IngestAdapter, ScanRecord
from .local import _resolve_chunks


class IsmrmrdIngestAdapter(IngestAdapter):
    name = "ismrmrd"

    def discover(
        self,
        root: str | Path,
        modality: str = "cartesian_3d",
        filename_like: str | None = None,
        limit: int = 200,
    ) -> list[ScanRecord]:
        root_p = Path(root)
        pattern = filename_like or "*.h5"
        records: list[ScanRecord] = []
        for p in sorted(root_p.rglob("*")):
            if not p.is_file() or not fnmatch.fnmatch(p.name, pattern):
                continue
            rel = p.relative_to(root_p)
            study = rel.parent.as_posix() if rel.parent != Path(".") else "ismrmrd"
            records.append(
                ScanRecord(
                    scan_key=f"{study}/{p.stem}",
                    study_id=study,
                    series_id=p.stem,
                    modality=modality,
                    filename=p.name,
                    source_uri=str(p.resolve()),
                )
            )
            if len(records) >= limit:
                break
        return records

    def ingest_to_store(
        self,
        record: ScanRecord,
        store: TensorStore,
        axes: tuple[str, ...] | None = None,
        chunk_axes: dict[str, int] | None = None,
    ) -> TensorSpec:
        import ismrmrd

        dset = ismrmrd.Dataset(record.source_uri, "dataset", create_if_needed=False)
        try:
            header = ismrmrd.xsd.CreateFromDocument(dset.read_xml_header())
            enc = header.encoding[0]
            e_space = enc.encodedSpace.matrixSize
            lims = enc.encodingLimits

            n_kx = int(e_space.x)
            n_ky = int(e_space.y)
            n_kz = max(1, int(e_space.z))
            n_phase = int(lims.phase.maximum) + 1 if lims.phase is not None else 1
            n_slice = int(lims.slice.maximum) + 1 if lims.slice is not None else 1

            # Determine coil count and readout length from first imaging acquisition
            n_acq = dset.number_of_acquisitions()
            n_coil = None
            for i in range(n_acq):
                acq = dset.read_acquisition(i)
                if not acq.is_flag_set(ismrmrd.ACQ_IS_NOISE_MEASUREMENT):
                    n_coil, n_kx = acq.data.shape
                    break
            if n_coil is None:
                raise RuntimeError(f"No imaging acquisitions found in {record.source_uri}")

            # Assemble Cartesian k-space: (phase, slice/kz, coil, ky, kx)
            n_z = max(n_kz, n_slice)
            kspace = np.zeros((n_phase, n_z, n_coil, n_ky, n_kx), dtype=np.complex64)

            for i in range(n_acq):
                acq = dset.read_acquisition(i)
                if acq.is_flag_set(ismrmrd.ACQ_IS_NOISE_MEASUREMENT):
                    continue
                idx = acq.idx
                ph = int(idx.phase)
                z = int(idx.kspace_encode_step_2) if n_kz > 1 else int(idx.slice)
                ky = int(idx.kspace_encode_step_1)
                if ph < n_phase and z < n_z and ky < n_ky:
                    kspace[ph, z, :, ky, :] = acq.data[:, :n_kx]

            # Reorder to (phase, coil, kz, ky, kx) so spatial axes stay contiguous
            kspace = np.transpose(kspace, (0, 2, 1, 3, 4))
            ax_names = ("phase", "coil", "kz", "ky", "kx")
            chunks = _resolve_chunks(kspace.shape, ax_names, chunk_axes or {"phase": 1})

            spec = TensorSpec(
                shape=kspace.shape,
                chunk_shape=chunks,
                axes=ax_names,
                dtype="complex64",
                metadata={
                    "scan_key": record.scan_key,
                    "source_uri": record.source_uri,
                    "n_acquisitions": n_acq,
                },
            )
            store.create(spec)
            step = chunks[0]
            for p0 in range(0, n_phase, step):
                p1 = min(p0 + step, n_phase)
                store.write_region(
                    (slice(p0, p1), slice(None), slice(None), slice(None), slice(None)),
                    kspace[p0:p1],
                )

            return spec
        finally:
            dset.close()


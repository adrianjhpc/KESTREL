import numpy as np
from kestrel.storage import TensorSpec, ZarrPosixStore, H5PosixStore
from kestrel.config import list_profiles, load_profile, profile_shell_exports
from kestrel.ingest.local import LocalIngestAdapter
from kestrel.stages.stage0_prep import run_stage0_prep
from kestrel.stages.stage1_recon import run_stage1_recon
from kestrel.stages.stage2_analyze import run_stage2_analyze


def test_zarr_posix_6d_flow_roundtrip(tmp_path):
    # Synthetic 4D Flow MRI k-space: (venc, phase, coil, kz, ky, kx)
    shape = (4, 5, 8, 6, 16, 16)
    chunks = (1, 1, 8, 6, 16, 16)
    axes = ("venc", "phase", "coil", "kz", "ky", "kx")
    spec = TensorSpec(shape=shape, chunk_shape=chunks, axes=axes, dtype="complex64")

    rng = np.random.default_rng(42)
    kspace = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    store_path = tmp_path / "scan_001"
    with ZarrPosixStore(store_path) as st:
        st.create(spec)
        for v in range(shape[0]):
            st.write_region((v, slice(None), slice(None), slice(None), slice(None), slice(None)), kspace[v])
        assert st.stats.bytes_written == kspace.nbytes

    # Reopen from disk and verify named-axis slicing + patch batching
    with ZarrPosixStore(store_path) as st:
        st.open(mode="r")
        assert st.spec.axes == axes
        phase2 = st.read_by_axes(venc=1, phase=2)
        np.testing.assert_allclose(phase2, kspace[1, 2])

        patches = st.read_patches([
            (0, slice(0, 2), slice(None), slice(0, 3), slice(4, 12), slice(4, 12)),
            (3, slice(2, 5), slice(None), slice(3, 6), slice(0, 8), slice(8, 16)),
        ])
        np.testing.assert_allclose(patches[0], kspace[0, 0:2, :, 0:3, 4:12, 4:12])
        np.testing.assert_allclose(patches[1], kspace[3, 2:5, :, 3:6, 0:8, 8:16])


def test_h5_posix_6d_flow_roundtrip(tmp_path):
    # Synthetic 4D Flow MRI k-space: (venc, phase, coil, kz, ky, kx)
    shape = (4, 5, 8, 6, 16, 16)
    chunks = (1, 1, 8, 6, 16, 16)
    axes = ("venc", "phase", "coil", "kz", "ky", "kx")
    spec = TensorSpec(shape=shape, chunk_shape=chunks, axes=axes, dtype="complex64")

    rng = np.random.default_rng(42)
    kspace = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    store_path = tmp_path / "scan_001"
    with H5PosixStore(store_path) as st:
        st.create(spec)
        for v in range(shape[0]):
            st.write_region((v, slice(None), slice(None), slice(None), slice(None), slice(None)), kspace[v])
        assert st.stats.bytes_written == kspace.nbytes

    # Reopen from disk and verify named-axis slicing + patch batching
    with H5PosixStore(store_path) as st:
        st.open(mode="r")
        assert st.spec.axes == axes
        phase2 = st.read_by_axes(venc=1, phase=2)
        np.testing.assert_allclose(phase2, kspace[1, 2])

        patches = st.read_patches([
            (0, slice(0, 2), slice(None), slice(0, 3), slice(4, 12), slice(4, 12)),
            (3, slice(2, 5), slice(None), slice(3, 6), slice(0, 8), slice(8, 16)),
        ])
        np.testing.assert_allclose(patches[0], kspace[0, 0:2, :, 0:3, 4:12, 4:12])
        np.testing.assert_allclose(patches[1], kspace[3, 2:5, :, 3:6, 0:8, 8:16])


def test_profile_and_local_ingest(tmp_path):
    assert "flow_4d" in list_profiles()
    prof = load_profile("flow_4d")
    assert prof.modality == "flow_4d"
    assert "PROF_MODALITY=flow_4d" in profile_shell_exports(prof)

    # Save a synthetic 4D k-space .npy and ingest via LocalIngestAdapter
    raw_dir = tmp_path / "raw" / "study01"
    raw_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    kspace = (rng.standard_normal((4, 6, 16, 16)) + 1j * rng.standard_normal((4, 6, 16, 16))).astype(np.complex64)
    np.save(raw_dir / "scan_a.npy", kspace)

    adapter = LocalIngestAdapter()
    records = adapter.discover(tmp_path / "raw", modality="cartesian_3d", filename_like="*.npy")
    assert len(records) == 1

    with ZarrPosixStore(tmp_path / "store") as st:
        spec = adapter.ingest_to_store(records[0], st, chunk_axes={"coil": 1})
        assert spec.axes == ("coil", "kz", "ky", "kx")
        assert spec.chunk_shape == (1, 6, 16, 16)
        np.testing.assert_allclose(st.read_by_axes(coil=2), kspace[2])


def test_e2e_pipeline_4d_flow(tmp_path):
    prof = load_profile("flow_4d")
    shape = (4, 3, 6, 4, 16, 16)  # (venc, phase, coil, kz, ky, kx)
    rng = np.random.default_rng(123)
    kspace = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    raw_file = tmp_path / "kdata.npy"
    np.save(raw_file, kspace)
    adapter = LocalIngestAdapter()
    rec = adapter.discover(tmp_path, modality="flow_4d", filename_like="*.npy")[0]

    with (
        ZarrPosixStore(tmp_path / "kspace") as k_st,
        ZarrPosixStore(tmp_path / "csm") as csm_st,
        ZarrPosixStore(tmp_path / "recon") as r_st,
    ):
        adapter.ingest_to_store(rec, k_st, axes=tuple(prof.ingest["axes"]), chunk_axes=prof.storage["chunk_axes"])
        csm_spec = run_stage0_prep(k_st, csm_st, prof)
        assert csm_spec is not None and csm_spec.axes == ("coil", "z", "y", "x")

        recon_spec = run_stage1_recon(k_st, r_st, prof, csm_store=csm_st, solver_name="csm_ifft")
        assert recon_spec.axes == ("venc", "phase", "z", "y", "x")
        assert recon_spec.shape == (4, 3, 4, 16, 16)

        metrics = run_stage2_analyze(r_st)
        assert metrics["is_complex"] is True
        assert metrics["max_mag"] > 0.0


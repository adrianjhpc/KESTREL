"""Unit tests for the 2-node split write/read benchmark and rank sharding."""
from kestrel.bench import make_bench_store, run_bench_read, run_bench_write


def test_bench_split_write_and_sharded_read_zarr(tmp_path):
    shape = (2, 4, 4, 2, 16, 16)
    store_dir = tmp_path / "zarr_bench" / "kspace"

    w_res = run_bench_write(
        make_bench_store("zarr-posix", store_dir),
        shape,
        tile_spatial=8,
        write_threads=2,
    )
    assert w_res["mode"] == "write"
    assert w_res["store_stats"]["mib_written"] > 0

    r0 = run_bench_read(
        make_bench_store("zarr-posix", store_dir),
        n_patches=8,
        patch_size=8,
        rank=0,
        world=2,
    )
    r1 = run_bench_read(
        make_bench_store("zarr-posix", store_dir),
        n_patches=8,
        patch_size=8,
        rank=1,
        world=2,
    )
    assert r0["slabs_read"] == 4
    assert r1["slabs_read"] == 4
    assert r0["patch_mib"] > 0
    assert r1["seq_mib"] > 0


def test_bench_split_write_and_read_h5(tmp_path):
    shape = (2, 2, 4, 2, 16, 16)
    store_dir = tmp_path / "h5_bench" / "kspace"

    w_res = run_bench_write(
        make_bench_store("h5-posix", store_dir),
        shape,
        tile_spatial=8,
        write_threads=4,  # should safely coerce to 1 for h5-posix
    )
    assert w_res["write_threads"] == 1
    assert w_res["store_stats"]["write_time_s"] > 0

    r_res = run_bench_read(
        make_bench_store("h5-posix", store_dir),
        skip_fft=True,
        n_patches=4,
        patch_size=8,
    )
    assert r_res["slabs_read"] == 4
    assert r_res["seq_mib"] > 0


def test_load_or_build_spec_from_write_json(tmp_path):
    import json
    from kestrel.bench import _load_or_build_spec

    write_json = tmp_path / "cold_1_raw-daos_write_r0.json"
    write_json.write_text(
        json.dumps({"write": {"shape": [4, 20, 16, 16, 128, 128], "chunk_shape": [1, 1, 16, 16, 64, 64]}})
    )
    spec = _load_or_build_spec(tmp_path, "cold_1", "raw-daos", (4, 8, 8, 8, 64, 64), tile_spatial=0)
    assert spec.shape == (4, 20, 16, 16, 128, 128)
    assert spec.chunk_shape == (1, 1, 16, 16, 64, 64)


def test_bench_cold_seq_and_cold_patch_aggregate(tmp_path):
    import argparse
    import json
    from kestrel.bench import aggregate_bench_reads, cmd_bench
    from kestrel.ledger import ScanLedger

    out_dir = tmp_path / "out"
    db_path = tmp_path / "ledger.db"

    def _ns(**kw):
        defaults = dict(
            mode="write",
            backend="h5-posix",
            output=str(out_dir),
            run_id="cold3_test",
            tag="",
            preset="small",
            shape="2,4,4,2,16,16",
            tile_spatial=8,
            write_threads=2,
            read_threads=1,
            seq_batch=0,
            solver="rss_ifft",
            skip_fft=True,
            skip_seq=False,
            patches=8,
            patch_size=8,
            rank=0,
            world=1,
            ledger=str(db_path),
            daos_pool=None,
            daos_cont=None,
            daos_prefix="kestrel_bench",
            handle_file=None,
        )
        defaults.update(kw)
        return argparse.Namespace(**defaults)

    # Phase 1: write
    cmd_bench(_ns(mode="write"))

    # Phase 2: 2-rank cold seq only (patches=0)
    for r in (0, 1):
        cmd_bench(_ns(mode="read", tag="seq", patches=0, rank=r, world=2))
    cmd_bench(_ns(mode="agg", tag="seq"))

    # Phase 3: 2-rank cold patch only (--skip-seq)
    for r in (0, 1):
        cmd_bench(_ns(mode="read", tag="patch", skip_seq=True, patches=8, rank=r, world=2))
    cmd_bench(_ns(mode="agg", tag="patch"))

    agg_seq = aggregate_bench_reads(out_dir, "cold3_test", "h5-posix", tag="seq")
    assert agg_seq["ranks"] == 2
    assert agg_seq["agg_seq_mib"] > 0
    assert agg_seq["agg_patch_mib"] == 0.0
    assert agg_seq["agg_read_mib_s"] == agg_seq["agg_seq_mib_s"]

    agg_patch = aggregate_bench_reads(out_dir, "cold3_test", "h5-posix", tag="patch")
    assert agg_patch["ranks"] == 2
    assert agg_patch["agg_seq_mib"] == 0.0
    assert agg_patch["agg_patch_mib"] > 0
    assert agg_patch["agg_read_mib_s"] == agg_patch["agg_patch_mib_s"]

    rows = {r["scan_key"]: json.loads(r["metrics_json"]) for r in ScanLedger(db_path).list_scans()}
    assert set(rows) == {
        "bench/cold3_test/write",
        "bench/cold3_test/seq",
        "bench/cold3_test/patch",
    }
    # Write logs wall-clock eff_write_mib_s
    w_row = rows["bench/cold3_test/write"]
    assert w_row["io"]["total"]["write_mib_s"] == w_row["bench"]["write"]["eff_write_mib_s"]
    # Seq & patch log aggregate multi-rank throughput
    assert rows["bench/cold3_test/seq"]["io"]["total"]["read_mib_s"] == agg_seq["agg_seq_mib_s"]
    assert rows["bench/cold3_test/patch"]["io"]["total"]["read_mib_s"] == agg_patch["agg_patch_mib_s"]


def test_bench_threaded_single_process_read_and_open_s(tmp_path):
    shape = (2, 4, 4, 2, 16, 16)
    store_dir = tmp_path / "zarr_thr" / "kspace"

    w_res = run_bench_write(
        make_bench_store("zarr-posix", store_dir),
        shape,
        tile_spatial=8,
        write_threads=2,
    )
    assert "open_s" in w_res and w_res["open_s"] >= 0.0

    r_res = run_bench_read(
        make_bench_store("zarr-posix", store_dir),
        skip_fft=True,
        n_patches=16,
        patch_size=8,
        read_threads=4,
        rank=0,
        world=1,
    )
    assert r_res["read_threads"] == 4
    assert r_res["slabs_read"] == 8
    assert r_res["open_s"] >= 0.0
    assert r_res["seq_mib"] > 0
    assert r_res["patch_mib"] > 0

    # h5-posix must coerce read_threads down to 1 safely
    h5_dir = tmp_path / "h5_thr" / "kspace"
    run_bench_write(make_bench_store("h5-posix", h5_dir), shape, tile_spatial=8)
    r_h5 = run_bench_read(
        make_bench_store("h5-posix", h5_dir),
        skip_fft=True,
        n_patches=4,
        patch_size=8,
        read_threads=8,
    )
    assert r_h5["read_threads"] == 1
    assert r_h5["open_s"] >= 0.0


def test_bench_seq_batch_matches_single_slab_checksum(tmp_path):
    shape = (2, 4, 4, 2, 16, 16)
    store_dir = tmp_path / "zarr_batch" / "kspace"
    w_res = run_bench_write(make_bench_store("zarr-posix", store_dir), shape, tile_spatial=8)
    assert w_res["write_io_mib_s"] >= 0.0

    for skip_fft in (True, False):
        r1 = run_bench_read(
            make_bench_store("zarr-posix", store_dir),
            skip_fft=skip_fft,
            n_patches=0,
            read_threads=1,
            seq_batch=1,
        )
        r4 = run_bench_read(
            make_bench_store("zarr-posix", store_dir),
            skip_fft=skip_fft,
            n_patches=0,
            read_threads=2,
            seq_batch=4,
        )
        assert r4["seq_batch"] == 4
        assert r4["slabs_read"] == r1["slabs_read"] == 8
        assert r4["seq_mib"] == r1["seq_mib"]
        assert abs(r4["checksum"] - r1["checksum"]) < 1e-5


def test_daos_handle_local2global_and_global2local_roundtrip(tmp_path, monkeypatch):
    import ctypes
    import json
    from concurrent.futures import ThreadPoolExecutor
    from kestrel.storage.daos_handles import (
        export_handles,
        hydrate_handles,
        maybe_hydrate_from_env,
    )

    class _FakeIov(ctypes.Structure):
        _fields_ = [
            ("iov_buf", ctypes.c_void_p),
            ("iov_buf_len", ctypes.c_size_t),
            ("iov_len", ctypes.c_size_t),
        ]

    class _FakeLib:
        def __init__(self):
            self.calls = []
            self._pool_blob = b"POOL_GLOB_BYTES_V1"
            self._cont_blob = b"CONT_GLOB_BYTES_V1"

        def daos_init(self):
            self.calls.append("daos_init")
            return 0

        def daos_pool_local2global(self, poh, iov_ptr):
            iov = iov_ptr._obj
            if not iov.iov_buf:
                iov.iov_buf_len = len(self._pool_blob)
                return 0
            ctypes.memmove(iov.iov_buf, self._pool_blob, len(self._pool_blob))
            iov.iov_len = len(self._pool_blob)
            self.calls.append(("pool_l2g", poh.value))
            return 0

        def daos_cont_local2global(self, coh, iov_ptr):
            iov = iov_ptr._obj
            if not iov.iov_buf:
                iov.iov_buf_len = len(self._cont_blob)
                return 0
            ctypes.memmove(iov.iov_buf, self._cont_blob, len(self._cont_blob))
            iov.iov_len = len(self._cont_blob)
            self.calls.append(("cont_l2g", coh.value))
            return 0

        def daos_pool_global2local(self, iov, poh_ptr):
            got = ctypes.string_at(iov.iov_buf, iov.iov_len)
            assert got == self._pool_blob
            poh_ptr._obj.value = 0x1111
            self.calls.append("pool_g2l")
            return 0

        def daos_cont_global2local(self, poh, iov, coh_ptr):
            assert poh.value == 0x1111
            got = ctypes.string_at(iov.iov_buf, iov.iov_len)
            assert got == self._cont_blob
            coh_ptr._obj.value = 0x2222
            self.calls.append("cont_g2l")
            return 0

    class _FakeFfi:
        DAOS_HDL_INVAL = 0
        daos_handle_t = ctypes.c_uint64
        d_iov_t = _FakeIov

        def __init__(self):
            self.libdaos = _FakeLib()

        def check_rc(self, rc, op):
            if rc != 0:
                raise RuntimeError(f"{op} failed: {rc}")

        def resolve_oclass(self, name):
            return {"S1": 1, "S8": 8, "SX": 99}.get(name, 1)

    class _FakeCtx:
        def __init__(self, ffi_obj):
            self.executor = ThreadPoolExecutor(max_workers=1)
            self.initialized = False
            self.pool_name = None
            self.cont_name = None
            self.poh = ffi_obj.daos_handle_t(ffi_obj.DAOS_HDL_INVAL)
            self.coh = ffi_obj.daos_handle_t(ffi_obj.DAOS_HDL_INVAL)
            self._ffi = ffi_obj

        def ensure_open(self, pool, cont):
            self.initialized = True
            self.pool_name = pool
            self.cont_name = cont
            self.poh = self._ffi.daos_handle_t(0xAAAA)
            self.coh = self._ffi.daos_handle_t(0xBBBB)

    ffi_src = _FakeFfi()
    ctx_src = _FakeCtx(ffi_src)
    payload = export_handles("tutorial", "c_test", ctx=ctx_src, ffi=ffi_src)
    assert payload["pool"] == "tutorial"
    assert payload["cont"] == "c_test"
    assert payload["pool_glob_bytes"] == len(b"POOL_GLOB_BYTES_V1")
    assert payload["cont_glob_bytes"] == len(b"CONT_GLOB_BYTES_V1")

    hfile = tmp_path / "handles.json"
    hfile.write_text(json.dumps(payload))
    monkeypatch.setenv("KESTREL_DAOS_HANDLE_FILE", str(hfile))

    ffi_dst = _FakeFfi()
    ctx_dst = _FakeCtx(ffi_dst)
    assert maybe_hydrate_from_env("tutorial", "c_test", ctx=ctx_dst, ffi=ffi_dst) is True
    assert ctx_dst.initialized is True
    assert ctx_dst.poh.value == 0x1111
    assert ctx_dst.coh.value == 0x2222
    assert ffi_dst.libdaos.calls == ["daos_init", "pool_g2l", "cont_g2l"]

    ffi_other = _FakeFfi()
    ctx_other = _FakeCtx(ffi_other)
    assert hydrate_handles("tutorial", "other_cont", payload, ctx=ctx_other, ffi=ffi_other) is False
    assert ctx_other.initialized is False

    ctx_src.executor.shutdown(wait=True)
    ctx_dst.executor.shutdown(wait=True)
    ctx_other.executor.shutdown(wait=True)


def test_daos_raw_tensor_refcount_safe_output_pool():
    import threading
    import numpy as np
    from kestrel.storage.daos_raw_backend import DAOSRawTensor

    inst = DAOSRawTensor.__new__(DAOSRawTensor)
    inst._out_pool_max_bytes = 64 * 1024 * 1024
    inst._out_pool_bytes = 0
    inst._out_pool = {}
    inst._pool_lock = threading.Lock()

    dt = np.dtype(np.complex64)
    a1 = inst._acquire_output((1, 1, 4, 4), dt)
    ptr1 = a1.ctypes.data
    a2 = inst._acquire_output((1, 1, 4, 4), dt)
    assert a2.ctypes.data != ptr1

    # While a squeezed view of a1 is held, a1 MUST NOT be reused
    v1 = a1.squeeze((0, 1))
    del a1
    a3 = inst._acquire_output((1, 1, 4, 4), dt)
    assert a3.ctypes.data != ptr1

    # Once all views are released, ptr1 is recycled
    del v1
    a4 = inst._acquire_output((1, 1, 4, 4), dt)
    assert a4.ctypes.data == ptr1


def test_bench_streaming_iter_read_regions_checksum(tmp_path):
    from kestrel.storage.zarr_posix import ZarrPosixStore

    shape = (2, 4, 4, 2, 16, 16)
    store_dir = tmp_path / "zarr_stream" / "kspace"
    run_bench_write(make_bench_store("zarr-posix", store_dir), shape, tile_spatial=8)

    class _StreamingZarrStore(ZarrPosixStore):
        def iter_read_regions(self, regions, *, max_inflight=4):
            # Yield in reverse order to verify order-independent bit-identical checksums
            for idx in range(len(regions) - 1, -1, -1):
                yield idx, self.read_region(regions[idx])

    for skip_fft in (True, False):
        ref = run_bench_read(
            make_bench_store("zarr-posix", store_dir),
            skip_fft=skip_fft,
            n_patches=0,
            read_threads=1,
            seq_batch=1,
        )
        streamed = run_bench_read(
            _StreamingZarrStore(store_dir),
            skip_fft=skip_fft,
            n_patches=0,
            read_threads=2,
            seq_batch=0,
        )
        assert streamed["seq_batch"] == 0
        assert streamed["slabs_read"] == ref["slabs_read"] == 8
        assert streamed["seq_mib"] == ref["seq_mib"]
        assert abs(streamed["checksum"] - ref["checksum"]) < 1e-5


def test_raw_daos_self_describing_metadata_and_cutout_env(monkeypatch):
    import ctypes
    import kestrel.storage.daos_raw_backend as drb
    from kestrel.storage.base import TensorSpec
    from kestrel.storage.raw_daos import RawDaosStore

    # 1. Verify RAW_CUTOUT_BATCH / RAW_CUTOUT_WORKERS are decoupled from RAW_READ_INFLIGHT
    monkeypatch.setenv("RAW_READ_INFLIGHT", "4")
    monkeypatch.setenv("RAW_READ_WORKERS", "8")
    monkeypatch.setenv("RAW_CUTOUT_BATCH", "8")
    monkeypatch.setenv("RAW_CUTOUT_WORKERS", "6")
    assert drb._resolve_patch_concurrency(4, 8) == (8, 6)

    monkeypatch.delenv("RAW_CUTOUT_BATCH", raising=False)
    monkeypatch.delenv("RAW_CUTOUT_WORKERS", raising=False)
    assert drb._resolve_patch_concurrency(4, 8) == (4, 8)

    # 2. Verify 1-RPC small & 2-RPC large metadata persistence + RawDaosStore(spec=None).open("r")
    class _Iov(ctypes.Structure):
        _fields_ = [("iov_buf", ctypes.c_void_p), ("iov_buf_len", ctypes.c_size_t), ("iov_len", ctypes.c_size_t)]

    class _Sgl(ctypes.Structure):
        _fields_ = [("sg_nr", ctypes.c_uint32), ("sg_nr_out", ctypes.c_uint32), ("sg_iovs", ctypes.POINTER(_Iov))]

    class _Range(ctypes.Structure):
        _fields_ = [("rg_idx", ctypes.c_uint64), ("rg_len", ctypes.c_uint64)]

    class _Iod(ctypes.Structure):
        _fields_ = [
            ("arr_nr", ctypes.c_uint32),
            ("arr_rgs", ctypes.POINTER(_Range)),
            ("arr_nr_short_read", ctypes.c_uint64),
            ("arr_nr_read", ctypes.c_uint64),
        ]

    mem_objs: dict[str, bytearray] = {}
    open_hdls: dict[int, str] = {}
    next_hdl = [100]

    class _FakeLib:
        def daos_array_open_with_attr(self, coh, oid, tx, mode, cell_sz, chunk_sz, aoh_ptr, ev):
            h = next_hdl[0]
            next_hdl[0] += 1
            open_hdls[h] = oid
            aoh_ptr._obj.value = h
            return 0

        def daos_array_write(self, aoh, tx, iod_ptr, sgl_ptr, ev):
            oid = open_hdls[aoh.value]
            iov = sgl_ptr._obj.sg_iovs.contents
            mem_objs[oid] = bytearray(ctypes.string_at(iov.iov_buf, iov.iov_len))
            return 0

        def daos_array_read(self, aoh, tx, iod_ptr, sgl_ptr, ev):
            oid = open_hdls[aoh.value]
            if oid not in mem_objs:
                return 0
            blob = bytes(mem_objs[oid])
            iov = sgl_ptr._obj.sg_iovs.contents
            n = min(len(blob), iov.iov_len)
            ctypes.memmove(iov.iov_buf, blob, n)
            return 0

        def daos_array_close(self, aoh, ev):
            open_hdls.pop(aoh.value, None)
            return 0

    class _FakeFfi:
        DAOS_HDL_INVAL = 0
        DAOS_TX_NONE = 0
        DAOS_OO_RO = 1
        DAOS_OO_RW = 2
        DAOS_OT_ARRAY_BYTE = 10
        OC_S1 = 1
        daos_handle_t = ctypes.c_uint64
        d_iov_t = _Iov
        d_sg_list_t = _Sgl
        daos_range_t = _Range
        daos_array_iod_t = _Iod
        libdaos = _FakeLib()

        def make_oid(self, coh, key, ot, oc):
            return key

        def check_rc(self, rc, op):
            if rc != 0:
                raise RuntimeError(f"{op}: {rc}")

    class _FakeCtx:
        coh = ctypes.c_uint64(42)
        oc_s1 = 1
        initialized = True

        def ensure_open(self, pool, cont):
            pass

    monkeypatch.setattr(drb, "_CTX", _FakeCtx())
    monkeypatch.setattr(drb, "ffi", _FakeFfi())
    monkeypatch.setattr(drb, "maybe_hydrate_from_env", lambda p, c: False)

    spec = TensorSpec(
        shape=(4, 25, 16, 32, 192, 192),
        chunk_shape=(1, 1, 16, 32, 64, 64),
        axes=("venc", "phase", "coil", "kz", "ky", "kx"),
        dtype="complex64",
        metadata={"benchmark": "flow_4d_synthetic"},
    )
    st_w = RawDaosStore("tutorial", "c_meta", prefix="run_meta/kspace")
    st_w.create(spec)
    st_w.close()

    # Open cold with spec=None -> loads TensorSpec directly from DAOS
    st_r = RawDaosStore("tutorial", "c_meta", prefix="run_meta/kspace", spec=None)
    st_r.open("r")
    assert st_r.spec == spec
    assert st_r._tensor._tile_shape == spec.chunk_shape
    # Also verify >64 KiB 2-RPC expansion path
    big_meta = {"payload": "x" * 70000}
    st_r._tensor.write_metadata(big_meta)
    assert st_r._tensor.read_metadata(probe_bytes=256) == big_meta
    st_r.close()

    # Missing prefix with spec=None raises cleanly
    st_missing = RawDaosStore("tutorial", "c_meta", prefix="missing/kspace", spec=None)
    try:
        st_missing.open("r")
        raise AssertionError("Expected RuntimeError when DAOS metadata is missing")
    except RuntimeError as exc:
        assert "TensorSpec" in str(exc)

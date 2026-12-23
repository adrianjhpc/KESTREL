"""N-D tiled DAOS array backend with sliding-window async Event Queue."""
from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import ctypes
import itertools
import json
import os
import queue
import struct
import sys
import threading
from typing import Any, Iterator
import numpy as np

from .daos_handles import maybe_hydrate_from_env

_SPEC_MAGIC = b"KST1"
_META_PROBE_BYTES = 65536


def _ensure_external_zarr_daos() -> None:
    from pathlib import Path
    for var in ("KESTREL_ZARR_DAOS_PATH", "OSTRICH_ZARR_DAOS_PATH", "OSPREY_ZARR_DAOS_PATH"):
        ext = os.environ.get(var)
        if ext and Path(ext).exists() and ext not in sys.path:
            sys.path.insert(0, ext)


_ZARR_DAOS_IMPORT_ERR = None
try:
    _ensure_external_zarr_daos()
    from zarr_daos.libdaos_store import _CTX, ffi
except ImportError as _exc:
    _CTX = None
    ffi = None
    _ZARR_DAOS_IMPORT_ERR = _exc


# Module-level shared IO worker pool and lazy per-thread Event Queues.
# Registered with atexit AFTER zarr_daos.libdaos_store import so Python's LIFO
# atexit order destroys our EQs before _CTX._shutdown calls daos_fini().
_RAW_IO_LOCK = threading.Lock()
_RAW_IO_EXECUTOR: ThreadPoolExecutor | None = None
_RAW_IO_WORKERS: int = 0
_RAW_EQ_TLS = threading.local()
_RAW_EQS: list[Any] = []
_RAW_ATEXIT_REGISTERED = False


def _bind_eq_api() -> None:
    if ffi is None or getattr(ffi.libdaos, "_kestrel_eq_api_bound", False):
        return
    if hasattr(ffi.libdaos.daos_eq_create, "argtypes") and ffi.libdaos.daos_eq_create.argtypes is None:
        ffi.libdaos.daos_eq_create.argtypes = [ctypes.POINTER(ffi.daos_handle_t)]
        ffi.libdaos.daos_eq_create.restype = ctypes.c_int
    if hasattr(ffi.libdaos.daos_eq_destroy, "argtypes") and ffi.libdaos.daos_eq_destroy.argtypes is None:
        ffi.libdaos.daos_eq_destroy.argtypes = [ffi.daos_handle_t, ctypes.c_int]
        ffi.libdaos.daos_eq_destroy.restype = ctypes.c_int
    try:
        setattr(ffi.libdaos, "_kestrel_eq_api_bound", True)
    except Exception:
        pass


def _shutdown_raw_io() -> None:
    global _RAW_IO_EXECUTOR, _RAW_IO_WORKERS
    with _RAW_IO_LOCK:
        ex = _RAW_IO_EXECUTOR
        _RAW_IO_EXECUTOR = None
        _RAW_IO_WORKERS = 0
        eqs = list(_RAW_EQS)
        _RAW_EQS.clear()
    if ex is not None:
        ex.shutdown(wait=True)
    if ffi is not None and _CTX is not None and _CTX.initialized:
        for eqh in eqs:
            try:
                ffi.libdaos.daos_eq_destroy(eqh, 1)
            except Exception:
                pass


def _get_raw_executor(min_workers: int = 8) -> ThreadPoolExecutor:
    global _RAW_IO_EXECUTOR, _RAW_IO_WORKERS, _RAW_ATEXIT_REGISTERED
    want = max(8, int(min_workers))
    with _RAW_IO_LOCK:
        if _RAW_IO_EXECUTOR is None or _RAW_IO_WORKERS < want:
            if _RAW_IO_EXECUTOR is not None:
                _RAW_IO_EXECUTOR.shutdown(wait=True)
            _RAW_IO_EXECUTOR = ThreadPoolExecutor(
                max_workers=want,
                thread_name_prefix="kestrel-raw-daos",
            )
            _RAW_IO_WORKERS = want
            if not _RAW_ATEXIT_REGISTERED:
                atexit.register(_shutdown_raw_io)
                _RAW_ATEXIT_REGISTERED = True
        return _RAW_IO_EXECUTOR


def _get_thread_eq() -> Any:
    eqh = getattr(_RAW_EQ_TLS, "eqh", None)
    if eqh is not None:
        return eqh
    _bind_eq_api()
    eqh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
    ffi.check_rc(ffi.libdaos.daos_eq_create(ctypes.byref(eqh)), "daos_eq_create")
    _RAW_EQ_TLS.eqh = eqh
    with _RAW_IO_LOCK:
        _RAW_EQS.append(eqh)
    return eqh


def _is_full_slices(slices: tuple[slice, ...], shape: tuple[int, ...]) -> bool:
    return all(
        sl.start in (None, 0) and sl.stop == dim and sl.step in (None, 1)
        for sl, dim in zip(slices, shape)
    )


def _resolve_patch_concurrency(batch_size: int, workers: int) -> tuple[int, int]:
    """Resolve (inflight, workers) for batched read_patches(), decoupled from streaming."""
    inflight_env = os.environ.get("RAW_CUTOUT_BATCH")
    if inflight_env is None or inflight_env == "":
        inflight_env = os.environ.get("RAW_READ_INFLIGHT")
    workers_env = os.environ.get("RAW_CUTOUT_WORKERS")
    if workers_env is None or workers_env == "":
        workers_env = os.environ.get("RAW_READ_WORKERS")
    inflight = max(1, int(inflight_env)) if inflight_env else max(1, int(batch_size))
    n_w = max(1, int(workers_env)) if workers_env else max(1, int(workers))
    return inflight, n_w


def _encode_metadata_blob(meta: dict[str, Any]) -> bytes:
    raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return struct.pack("<4sI", _SPEC_MAGIC, len(raw)) + raw


def _parse_metadata_header(buf: bytes) -> int | None:
    if len(buf) < 8 or buf[:4] != _SPEC_MAGIC:
        return None
    (n,) = struct.unpack("<I", buf[4:8])
    return int(n) if n > 0 else None


class DAOSRawTensor:
    """N-D tiled DAOS byte-array backend with sliding-window async EQ.

    Connects directly through `zarr_daos.libdaos_store._CTX` (bypassing
    `DAOSArrayStore` KV open and 16-EQ prewarming), persists self-describing
    JSON metadata in a single S1 byte-array object, uses per-thread reusable
    RDMA slot scratch buffers, a refcount-safe output slab pool, and supports
    continuous zero-barrier streaming via `iter_read_patches()`.
    """

    def __init__(
        self,
        pool: str,
        cont: str,
        prefix: str,
        tile_shape: tuple[int, ...] | None = None,
        read_only: bool = False,
        oclass: str | None = None,
    ):
        if _CTX is None or ffi is None:
            raise ImportError(
                "DAOSRawTensor requires libdaos bindings from zarr-DAOS. "
                "Install zarr-DAOS or set KESTREL_ZARR_DAOS_PATH=/path/to/zarr-DAOS."
            ) from _ZARR_DAOS_IMPORT_ERR
        # Hydrate _CTX via global2local if KESTREL_DAOS_HANDLE_FILE is active;
        # _CTX.ensure_open() is a 0.000s no-op when already hydrated.
        maybe_hydrate_from_env(pool, cont)
        _CTX.ensure_open(pool, cont)

        clean_prefix = prefix.strip("/")
        self._prefix = f"{clean_prefix}/raw_tile" if clean_prefix else "raw_tile"
        self._tile_shape = tuple(tile_shape) if tile_shape is not None else None
        self._read_only = read_only
        self._stripe_size = int(os.environ.get("RAW_DAOS_STRIPE_SIZE", 1048576))
        oc = (oclass or os.environ.get("RAW_DAOS_OCLASS", "S1")).strip().upper()
        self._oclass_name = oc
        self._oc = getattr(ffi, f"OC_{oc}", None) or ffi.libdaos.daos_oclass_name2id(oc.encode())
        self._meta_oc = getattr(_CTX, "oc_s1", 0) or self._oc

        # Per-thread reusable RDMA slot scratch buffers
        self._tls = threading.local()
        self._slot_buf_lock = threading.Lock()
        self._all_slot_bufs: list[list[np.ndarray | None]] = []

        # Refcount-safe output buffer pool for repeated batch / streaming reads
        pool_mb = int(os.environ.get("RAW_OUT_POOL_MB", "3072"))
        self._out_pool_max_bytes = max(0, pool_mb) * 1024 * 1024
        self._out_pool_bytes = 0
        self._out_pool: dict[tuple[tuple[int, ...], str], list[np.ndarray]] = {}
        self._pool_lock = threading.Lock()

    def set_tile_shape(self, tile_shape: tuple[int, ...]) -> None:
        self._tile_shape = tuple(tile_shape)

    def _require_tile_shape(self) -> tuple[int, ...]:
        if self._tile_shape is None:
            raise RuntimeError("DAOSRawTensor tile_shape is not set.")
        return self._tile_shape

    def _meta_oid(self):
        return ffi.make_oid(_CTX.coh, f"{self._prefix}:__kestrel_spec__", ffi.DAOS_OT_ARRAY_BYTE, self._meta_oc)

    def _sync_meta_io(self, aoh: Any, arr: np.ndarray, is_write: bool) -> int:
        nb = arr.nbytes
        iov = ffi.d_iov_t()
        iov.iov_buf = ctypes.c_void_p(arr.ctypes.data)
        iov.iov_buf_len = nb
        iov.iov_len = nb
        sgl = ffi.d_sg_list_t()
        sgl.sg_nr = 1
        sgl.sg_nr_out = 0
        sgl.sg_iovs = ctypes.pointer(iov)
        rg = ffi.daos_range_t()
        rg.rg_idx = 0
        rg.rg_len = nb
        iod = ffi.daos_array_iod_t()
        iod.arr_nr = 1
        iod.arr_rgs = ctypes.pointer(rg)
        iod.arr_nr_short_read = 0
        iod.arr_nr_read = 0
        fn = ffi.libdaos.daos_array_write if is_write else ffi.libdaos.daos_array_read
        return int(fn(aoh, ffi.DAOS_TX_NONE, ctypes.byref(iod), ctypes.byref(sgl), None))

    def write_metadata(self, meta: dict[str, Any]) -> None:
        """Persist self-describing JSON metadata inside DAOS (1 RPC)."""
        blob = _encode_metadata_blob(meta)
        arr = np.frombuffer(blob, dtype=np.uint8)
        aoh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        ffi.check_rc(
            ffi.libdaos.daos_array_open_with_attr(
                _CTX.coh, self._meta_oid(), ffi.DAOS_TX_NONE, ffi.DAOS_OO_RW,
                1, self._stripe_size, ctypes.byref(aoh), None,
            ),
            "daos_array_open_with_attr(meta_w)",
        )
        try:
            ffi.check_rc(self._sync_meta_io(aoh, arr, is_write=True), "daos_array_write(meta)")
        finally:
            ffi.libdaos.daos_array_close(aoh, None)

    def read_metadata(self, probe_bytes: int = _META_PROBE_BYTES) -> dict[str, Any] | None:
        """Load persisted JSON metadata from DAOS (1 RPC for specs <= 64 KiB)."""
        aoh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        rc = ffi.libdaos.daos_array_open_with_attr(
            _CTX.coh, self._meta_oid(), ffi.DAOS_TX_NONE, ffi.DAOS_OO_RO,
            1, self._stripe_size, ctypes.byref(aoh), None,
        )
        if rc != 0:
            return None
        try:
            buf = np.zeros(max(64, int(probe_bytes)), dtype=np.uint8)
            rc = self._sync_meta_io(aoh, buf, is_write=False)
            if rc != 0:
                return None
            raw = buf.tobytes()
            n = _parse_metadata_header(raw)
            if n is None:
                return None
            if 8 + n <= len(raw):
                return json.loads(raw[8 : 8 + n].decode("utf-8"))
            # Large metadata (> 64 KiB, e.g. verbose MRI headers): fetch exact size
            big = np.zeros(8 + n, dtype=np.uint8)
            rc = self._sync_meta_io(aoh, big, is_write=False)
            if rc != 0:
                return None
            return json.loads(big.tobytes()[8 : 8 + n].decode("utf-8"))
        finally:
            ffi.libdaos.daos_array_close(aoh, None)

    def _get_slot_bufs(self, m: int) -> list[np.ndarray | None]:
        bufs: list[np.ndarray | None] | None = getattr(self._tls, "slot_bufs", None)
        if bufs is None:
            bufs = [None] * m
            self._tls.slot_bufs = bufs
            with self._slot_buf_lock:
                self._all_slot_bufs.append(bufs)
        elif len(bufs) < m:
            bufs.extend([None] * (m - len(bufs)))
        return bufs

    def _acquire_output(self, out_shape: tuple[int, ...], dt: np.dtype) -> np.ndarray:
        if self._out_pool_max_bytes <= 0:
            return np.empty(out_shape, dtype=dt)
        key = (out_shape, dt.str)
        with self._pool_lock:
            bucket = self._out_pool.get(key)
            if bucket is not None:
                for i in range(len(bucket)):
                    # Refcount == 2 means only `bucket` and the getrefcount arg hold a ref;
                    # any live caller variable or NumPy view (via `.base`) bumps refcount >= 3.
                    if sys.getrefcount(bucket[i]) == 2:
                        return bucket[i]
            arr = np.empty(out_shape, dtype=dt)
            if self._out_pool_bytes + arr.nbytes <= self._out_pool_max_bytes:
                self._out_pool.setdefault(key, []).append(arr)
                self._out_pool_bytes += arr.nbytes
            return arr

    def close(self) -> None:
        with self._pool_lock:
            self._out_pool.clear()
            self._out_pool_bytes = 0
        with self._slot_buf_lock:
            for bufs in self._all_slot_bufs:
                bufs.clear()
            self._all_slot_bufs.clear()

    def _tile_oid(self, tile_idx: tuple[int, ...]):
        key = "_".join(map(str, tile_idx))
        return ffi.make_oid(_CTX.coh, f"{self._prefix}:{key}", ffi.DAOS_OT_ARRAY_BYTE, self._oc)

    def _open_tile_local(self, tile_idx: tuple[int, ...], mode: int) -> Any:
        aoh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        ffi.check_rc(
            ffi.libdaos.daos_array_open_with_attr(
                _CTX.coh, self._tile_oid(tile_idx), ffi.DAOS_TX_NONE, mode,
                1, self._stripe_size, ctypes.byref(aoh), None,
            ),
            "daos_array_open_with_attr",
        )
        return aoh

    def _tiles_for_bounds(
        self, shape: tuple[int, ...], bounds: tuple[tuple[int, int], ...]
    ):
        tile_shape = self._require_tile_shape()
        axis_ranges = [
            range(b0 // c_sz, (b1 - 1) // c_sz + 1)
            for c_sz, (b0, b1) in zip(tile_shape, bounds)
        ]
        for tile_idx in itertools.product(*axis_ranges):
            t_shape, src_sl, dst_sl = [], [], []
            for idx, dim_len, c_sz, (b0, b1) in zip(tile_idx, shape, tile_shape, bounds):
                t0, t1 = idx * c_sz, min((idx + 1) * c_sz, dim_len)
                o0, o1 = max(b0, t0), min(b1, t1)
                t_shape.append(t1 - t0)
                src_sl.append(slice(o0 - t0, o1 - t0))
                dst_sl.append(slice(o0 - b0, o1 - b0))
            yield tile_idx, tuple(t_shape), tuple(src_sl), tuple(dst_sl)

    def _run_sliding_eq(self, items: list, n_w: int, inflight: int, mode: int, is_write: bool, prep_fn, done_fn) -> None:
        if not items:
            return
        work_q: queue.SimpleQueue = queue.SimpleQueue()
        for it in items:
            work_q.put(it)
        n_shards = max(1, min(n_w, len(items)))
        io_call = ffi.libdaos.daos_array_write if is_write else ffi.libdaos.daos_array_read
        tag = "raw_tile_write" if is_write else "raw_tile_read"

        def _worker() -> None:
            eqh, m = _get_thread_eq(), max(1, inflight)
            slot_bufs = self._get_slot_bufs(m)
            events, rgs = (ffi.daos_event_t * m)(), (ffi.daos_range_t * m)()
            iovs, sgls, iods = (ffi.d_iov_t * m)(), (ffi.d_sg_list_t * m)(), (ffi.daos_array_iod_t * m)()
            ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
            addr_to_slot = {ctypes.addressof(events[i]): i for i in range(m)}
            free_slots, inited, aohs, slots = list(range(m)), [False] * m, [None] * m, [None] * m
            active = 0

            def _alloc_slot(s_idx: int, nb: int) -> np.ndarray:
                sb = slot_bufs[s_idx]
                if sb is None or sb.nbytes < nb:
                    sb = np.empty(nb, dtype=np.uint8)
                    slot_bufs[s_idx] = sb
                return sb[:nb]

            try:
                while True:
                    while free_slots:
                        try:
                            item = work_q.get_nowait()
                        except queue.Empty:
                            break
                        s = free_slots.pop()
                        tile_idx, buf, payload = prep_fn(item, lambda nb, _s=s: _alloc_slot(_s, nb))
                        slots[s] = (buf, payload)
                        aoh = self._open_tile_local(tile_idx, mode)
                        aohs[s] = aoh
                        ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[s]), eqh, None), "event_init")
                        inited[s] = True
                        nb = buf.nbytes
                        iovs[s].iov_buf = ctypes.c_void_p(buf.ctypes.data)
                        iovs[s].iov_buf_len = nb
                        iovs[s].iov_len = nb
                        sgls[s].sg_nr = 1
                        sgls[s].sg_nr_out = 0
                        sgls[s].sg_iovs = ctypes.pointer(iovs[s])
                        rgs[s].rg_idx = 0
                        rgs[s].rg_len = nb
                        iods[s].arr_nr = 1
                        iods[s].arr_rgs = ctypes.pointer(rgs[s])
                        iods[s].arr_nr_short_read = 0
                        iods[s].arr_nr_read = 0
                        ffi.check_rc(
                            io_call(aoh, ffi.DAOS_TX_NONE, ctypes.byref(iods[s]), ctypes.byref(sgls[s]), ctypes.byref(events[s])),
                            tag,
                        )
                        active += 1
                    if active == 0:
                        break
                    rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, active, ev_ptrs)
                    if rc < 0:
                        ffi.check_rc(rc, f"daos_eq_poll({tag})")
                    done = []
                    for j in range(rc):
                        s = addr_to_slot[ctypes.addressof(ev_ptrs[j].contents)]
                        err = ev_ptrs[j].contents.ev_error
                        ffi.libdaos.daos_event_fini(ctypes.byref(events[s]))
                        inited[s] = False
                        ffi.libdaos.daos_array_close(aohs[s], None)
                        aohs[s] = None
                        done.append((s, err, slots[s]))
                        slots[s] = None
                        active -= 1
                    for s, err, (buf, payload) in done:
                        try:
                            ffi.check_rc(err, f"{tag}_completion")
                            if done_fn is not None and payload is not None:
                                done_fn(buf, payload)
                        finally:
                            free_slots.append(s)
            finally:
                while active > 0:
                    rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, active, ev_ptrs)
                    if rc <= 0:
                        break
                    active -= rc
                for i, flg in enumerate(inited):
                    if flg:
                        ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                for aoh in aohs:
                    if aoh is not None:
                        ffi.libdaos.daos_array_close(aoh, None)

        ex = _get_raw_executor(n_shards)
        for f in [ex.submit(_worker) for _ in range(n_shards)]:
            f.result()

    def write_bounds(
        self,
        shape: tuple[int, ...],
        bounds: tuple[tuple[int, int], ...],
        data: np.ndarray,
        batch_size: int = 4,
    ) -> None:
        """Write a tile-aligned N-D region into DAOS."""
        tile_shape = self._require_tile_shape()
        for (b0, b1), dim_len, c_sz in zip(bounds, shape, tile_shape):
            if b0 % c_sz != 0 or (b1 != dim_len and b1 % c_sz != 0):
                raise ValueError(
                    f"DAOSRawTensor writes must be tile-aligned: bounds={bounds}, tile_shape={tile_shape}"
                )
        items = list(self._tiles_for_bounds(shape, bounds))
        inflight = int(os.environ.get("RAW_WRITE_INFLIGHT", batch_size))
        n_w = int(os.environ.get("RAW_WRITE_WORKERS", 8))

        def _prep_write(it, alloc_slot):
            tile_idx, _t_shape, _src_sl, dst_sl = it
            src = data[dst_sl]
            if src.flags.c_contiguous:
                return tile_idx, src, None
            raw = alloc_slot(src.nbytes)
            dst_view = raw.view(src.dtype).reshape(src.shape)
            np.copyto(dst_view, src)
            return tile_idx, dst_view, None

        self._run_sliding_eq(items, n_w, inflight, ffi.DAOS_OO_RW, True, _prep_write, None)

    def read_patches(
        self,
        shape: tuple[int, ...],
        bounds_list: list[tuple[tuple[int, int], ...]],
        dtype=np.complex64,
        batch_size: int = 8,
        workers: int = 8,
    ) -> list[np.ndarray]:
        """Batch-read N-D patches with automatic tile deduplication.

        Uses `RAW_CUTOUT_BATCH` / `RAW_CUTOUT_WORKERS` (falling back to
        `RAW_READ_INFLIGHT` / `RAW_READ_WORKERS`) so random-patch inflight
        depth is tuned independently of sequential streaming.
        """
        if not bounds_list:
            return []
        dt = np.dtype(dtype)
        itemsize = dt.itemsize
        outputs = [
            self._acquire_output(tuple(b1 - b0 for b0, b1 in bounds), dt)
            for bounds in bounds_list
        ]
        tile_specs: dict[tuple[int, ...], tuple[int, ...]] = {}
        tile_targets: dict[tuple[int, ...], list] = {}
        for pi, bounds in enumerate(bounds_list):
            for tile_idx, t_shape, src_sl, dst_sl in self._tiles_for_bounds(shape, bounds):
                tile_specs[tile_idx] = t_shape
                tile_targets.setdefault(tile_idx, []).append((pi, src_sl, dst_sl))

        items = [(k, tile_specs[k], tile_targets[k]) for k in tile_specs]
        inflight, n_w = _resolve_patch_concurrency(batch_size, workers)

        def _prep_read(it, alloc_slot):
            tile_idx, t_shape, targets = it
            # Zero-copy fast path: single full-tile target into a C-contiguous slice
            if len(targets) == 1:
                pi, src_sl, dst_sl = targets[0]
                if _is_full_slices(src_sl, t_shape):
                    dst_view = outputs[pi][dst_sl]
                    if dst_view.flags.c_contiguous and dst_view.shape == t_shape:
                        return tile_idx, dst_view, None
            nb = int(np.prod(t_shape)) * itemsize
            buf = alloc_slot(nb).view(dt).reshape(t_shape)
            return tile_idx, buf, targets

        def _done(buf, targets):
            for pi, src_sl, dst_sl in targets:
                outputs[pi][dst_sl] = buf[src_sl]

        self._run_sliding_eq(items, n_w, inflight, ffi.DAOS_OO_RO, False, _prep_read, _done)
        return outputs

    def iter_read_patches(
        self,
        shape: tuple[int, ...],
        bounds_list: list[tuple[tuple[int, int], ...]],
        dtype=np.complex64,
        batch_size: int = 4,
        workers: int = 8,
        max_inflight_outputs: int = 12,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Stream N-D regions continuously with zero inter-batch drain barriers.

        Yields `(index, array)` as soon as all tiles for a region complete while
        keeping at most `max_inflight_outputs` output arrays live in memory.
        """
        if not bounds_list:
            return
        dt = np.dtype(dtype)
        itemsize = dt.itemsize
        n_regions = len(bounds_list)
        inflight = max(1, int(os.environ.get("RAW_READ_INFLIGHT", batch_size)))
        n_w = max(1, int(os.environ.get("RAW_READ_WORKERS", workers)))
        n_shards = max(1, min(n_w, n_regions * 4))
        cap = max(1, min(int(max_inflight_outputs), n_regions))

        slab_sem = threading.Semaphore(cap)
        work_q: queue.Queue = queue.Queue()
        ready_q: queue.Queue = queue.Queue()
        stop_evt = threading.Event()
        err_lock = threading.Lock()
        err_box: list[BaseException] = []
        state_lock = threading.Lock()
        pending_out: dict[int, np.ndarray] = {}
        pending_rem: dict[int, int] = {}

        def _record_error(exc: BaseException) -> None:
            with err_lock:
                if not err_box:
                    err_box.append(exc)
            stop_evt.set()
            ready_q.put(("ERR", exc))

        def _feeder() -> None:
            try:
                for pi, bounds in enumerate(bounds_list):
                    if stop_evt.is_set():
                        break
                    slab_sem.acquire()
                    if stop_evt.is_set():
                        break
                    out_shape = tuple(b1 - b0 for b0, b1 in bounds)
                    out_arr = self._acquire_output(out_shape, dt)
                    tiles = list(self._tiles_for_bounds(shape, bounds))
                    if not tiles:
                        ready_q.put(("ITEM", (pi, out_arr)))
                        out_arr = None
                        continue
                    with state_lock:
                        pending_out[pi] = out_arr
                        pending_rem[pi] = len(tiles)
                    out_arr = None
                    for tile_idx, t_shape, src_sl, dst_sl in tiles:
                        work_q.put((pi, tile_idx, t_shape, src_sl, dst_sl))
            except BaseException as exc:
                _record_error(exc)
            finally:
                for _ in range(n_shards):
                    work_q.put(None)

        def _worker() -> None:
            eqh, m = _get_thread_eq(), inflight
            slot_bufs = self._get_slot_bufs(m)
            events, rgs = (ffi.daos_event_t * m)(), (ffi.daos_range_t * m)()
            iovs, sgls, iods = (ffi.d_iov_t * m)(), (ffi.d_sg_list_t * m)(), (ffi.daos_array_iod_t * m)()
            ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
            addr_to_slot = {ctypes.addressof(events[i]): i for i in range(m)}
            free_slots, inited, aohs, slots = list(range(m)), [False] * m, [None] * m, [None] * m
            active = 0
            eof = False

            def _alloc_slot(s_idx: int, nb: int) -> np.ndarray:
                sb = slot_bufs[s_idx]
                if sb is None or sb.nbytes < nb:
                    sb = np.empty(nb, dtype=np.uint8)
                    slot_bufs[s_idx] = sb
                return sb[:nb]

            try:
                while True:
                    while free_slots and not eof:
                        if active == 0:
                            item = work_q.get()
                        else:
                            try:
                                item = work_q.get_nowait()
                            except queue.Empty:
                                break
                        if item is None:
                            eof = True
                            break
                        if stop_evt.is_set():
                            continue
                        pi, tile_idx, t_shape, src_sl, dst_sl = item
                        s = free_slots.pop()
                        with state_lock:
                            out_arr = pending_out[pi]
                        zero_copy = False
                        if _is_full_slices(src_sl, t_shape):
                            dst_view = out_arr[dst_sl]
                            if dst_view.flags.c_contiguous and dst_view.shape == t_shape:
                                buf = dst_view
                                zero_copy = True
                        if not zero_copy:
                            nb = int(np.prod(t_shape)) * itemsize
                            buf = _alloc_slot(s, nb).view(dt).reshape(t_shape)
                        slots[s] = (buf, pi, src_sl, dst_sl, zero_copy)
                        out_arr = None
                        aoh = self._open_tile_local(tile_idx, ffi.DAOS_OO_RO)
                        aohs[s] = aoh
                        ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[s]), eqh, None), "event_init")
                        inited[s] = True
                        nb = buf.nbytes
                        iovs[s].iov_buf = ctypes.c_void_p(buf.ctypes.data)
                        iovs[s].iov_buf_len = nb
                        iovs[s].iov_len = nb
                        sgls[s].sg_nr = 1
                        sgls[s].sg_nr_out = 0
                        sgls[s].sg_iovs = ctypes.pointer(iovs[s])
                        rgs[s].rg_idx = 0
                        rgs[s].rg_len = nb
                        iods[s].arr_nr = 1
                        iods[s].arr_rgs = ctypes.pointer(rgs[s])
                        iods[s].arr_nr_short_read = 0
                        iods[s].arr_nr_read = 0
                        ffi.check_rc(
                            ffi.libdaos.daos_array_read(
                                aoh, ffi.DAOS_TX_NONE, ctypes.byref(iods[s]), ctypes.byref(sgls[s]), ctypes.byref(events[s])
                            ),
                            "raw_tile_stream_read",
                        )
                        active += 1
                    if active == 0:
                        if eof:
                            break
                        continue
                    rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, active, ev_ptrs)
                    if rc < 0:
                        ffi.check_rc(rc, "daos_eq_poll(raw_tile_stream_read)")
                    done = []
                    for j in range(rc):
                        s = addr_to_slot[ctypes.addressof(ev_ptrs[j].contents)]
                        err = ev_ptrs[j].contents.ev_error
                        ffi.libdaos.daos_event_fini(ctypes.byref(events[s]))
                        inited[s] = False
                        ffi.libdaos.daos_array_close(aohs[s], None)
                        aohs[s] = None
                        done.append((s, err, slots[s]))
                        slots[s] = None
                        active -= 1
                    for s, err, (buf, pi, src_sl, dst_sl, zero_copy) in done:
                        try:
                            ffi.check_rc(err, "raw_tile_stream_read_completion")
                            if not stop_evt.is_set():
                                with state_lock:
                                    out_arr = pending_out.get(pi)
                                if out_arr is not None:
                                    if not zero_copy:
                                        out_arr[dst_sl] = buf[src_sl]
                                    out_arr = None
                                    done_arr = None
                                    with state_lock:
                                        pending_rem[pi] -= 1
                                        if pending_rem[pi] == 0:
                                            del pending_rem[pi]
                                            done_arr = pending_out.pop(pi)
                                    if done_arr is not None:
                                        ready_q.put(("ITEM", (pi, done_arr)))
                                        done_arr = None
                        finally:
                            buf = None
                            free_slots.append(s)
            except BaseException as exc:
                _record_error(exc)
            finally:
                while active > 0:
                    rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, active, ev_ptrs)
                    if rc <= 0:
                        break
                    active -= rc
                for i, flg in enumerate(inited):
                    if flg:
                        ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                for aoh in aohs:
                    if aoh is not None:
                        ffi.libdaos.daos_array_close(aoh, None)

        ex = _get_raw_executor(n_shards)
        feeder_t = threading.Thread(target=_feeder, name="kestrel-raw-feeder", daemon=True)
        feeder_t.start()
        worker_futs = [ex.submit(_worker) for _ in range(n_shards)]
        yielded = 0
        try:
            while yielded < n_regions:
                kind, val = ready_q.get()
                if kind == "ERR":
                    raise val
                pi, arr = val
                val = None
                yielded += 1
                yield pi, arr
                arr = None
                slab_sem.release()
        finally:
            stop_evt.set()
            for _ in range(n_regions + cap):
                slab_sem.release()
            feeder_t.join()
            for f in worker_futs:
                f.result()
            with state_lock:
                pending_out.clear()
                pending_rem.clear()
            with err_lock:
                if err_box and yielded == n_regions:
                    raise err_box[0]

"""N-D tiled DAOS array backend with sliding-window async Event Queue."""
from __future__ import annotations

import ctypes
import itertools
import os
import queue
import numpy as np


def _ensure_external_zarr_daos() -> None:
    import sys
    from pathlib import Path
    for var in ("KESTREL_ZARR_DAOS_PATH", "OSTRICH_ZARR_DAOS_PATH", "OSPREY_ZARR_DAOS_PATH"):
        ext = os.environ.get(var)
        if ext and Path(ext).exists() and ext not in sys.path:
            sys.path.insert(0, ext)


_ZARR_DAOS_IMPORT_ERR = None
try:
    _ensure_external_zarr_daos()
    from zarr_daos.libdaos_store import DAOSArrayStore, _CTX, ffi
except ImportError as _exc:
    DAOSArrayStore = None
    _CTX = None
    ffi = None
    _ZARR_DAOS_IMPORT_ERR = _exc


class DAOSRawTensor:
    """N-D tiled DAOS byte-array backend with sliding-window async EQ."""

    def __init__(
        self,
        pool: str,
        cont: str,
        prefix: str,
        tile_shape: tuple[int, ...],
        read_only: bool = False,
        oclass: str | None = None,
    ):
        if DAOSArrayStore is None:
            raise ImportError(
                "DAOSRawTensor requires libdaos bindings from zarr-DAOS. "
                "Install zarr-DAOS or set KESTREL_ZARR_DAOS_PATH=/path/to/zarr-DAOS."
            ) from _ZARR_DAOS_IMPORT_ERR
        self._store = DAOSArrayStore(pool=pool, cont=cont, prefix=prefix, read_only=read_only)
        if hasattr(self._store, "_ensure_open_sync"):
            self._store._ensure_open_sync()
        self._prefix = self._store._full_key("raw_tile")
        self._tile_shape = tile_shape
        oc = (oclass or os.environ.get("RAW_DAOS_OCLASS", "S1")).strip().upper()
        self._oclass_name = oc
        self._oc = getattr(ffi, f"OC_{oc}", None) or ffi.libdaos.daos_oclass_name2id(oc.encode())

    def close(self) -> None:
        self._store.close()

    def _tile_oid(self, tile_idx: tuple[int, ...]):
        key = "_".join(map(str, tile_idx))
        return ffi.make_oid(_CTX.coh, f"{self._prefix}:{key}", ffi.DAOS_OT_ARRAY_BYTE, self._oc)

    def _open_tile_local(self, tile_idx: tuple[int, ...], mode: int) -> ffi.daos_handle_t:
        aoh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        ffi.check_rc(
            ffi.libdaos.daos_array_open_with_attr(
                _CTX.coh, self._tile_oid(tile_idx), ffi.DAOS_TX_NONE, mode,
                1, self._store.stripe_size, ctypes.byref(aoh), None,
            ),
            "daos_array_open_with_attr",
        )
        return aoh

    def _tiles_for_bounds(
        self, shape: tuple[int, ...], bounds: tuple[tuple[int, int], ...]
    ):
        axis_ranges = [
            range(b0 // c_sz, (b1 - 1) // c_sz + 1)
            for c_sz, (b0, b1) in zip(self._tile_shape, bounds)
        ]
        for tile_idx in itertools.product(*axis_ranges):
            t_shape, src_sl, dst_sl = [], [], []
            for idx, dim_len, c_sz, (b0, b1) in zip(tile_idx, shape, self._tile_shape, bounds):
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
            eqh, m = self._store._get_thread_eq(), max(1, inflight)
            events, rgs = (ffi.daos_event_t * m)(), (ffi.daos_range_t * m)()
            iovs, sgls, iods = (ffi.d_iov_t * m)(), (ffi.d_sg_list_t * m)(), (ffi.daos_array_iod_t * m)()
            ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
            addr_to_slot = {ctypes.addressof(events[i]): i for i in range(m)}
            free_slots, inited, aohs, slots = list(range(m)), [False] * m, [None] * m, [None] * m
            active = 0
            try:
                while True:
                    while free_slots:
                        try:
                            item = work_q.get_nowait()
                        except queue.Empty:
                            break
                        s = free_slots.pop()
                        tile_idx, buf, payload = prep_fn(item)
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
                        done.append((err, slots[s]))
                        slots[s] = None
                        active -= 1
                        free_slots.append(s)
                    for err, (buf, payload) in done:
                        ffi.check_rc(err, f"{tag}_completion")
                        if done_fn is not None:
                            done_fn(buf, payload)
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

        ex = self._store._ensure_executor()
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
        for (b0, b1), dim_len, c_sz in zip(bounds, shape, self._tile_shape):
            if b0 % c_sz != 0 or (b1 != dim_len and b1 % c_sz != 0):
                raise ValueError(
                    f"DAOSRawTensor writes must be tile-aligned: bounds={bounds}, tile_shape={self._tile_shape}"
                )
        items = list(self._tiles_for_bounds(shape, bounds))
        inflight = int(os.environ.get("RAW_WRITE_INFLIGHT", batch_size))
        n_w = int(os.environ.get("RAW_WRITE_WORKERS", self._store._effective_workers()))
        self._run_sliding_eq(
            items, n_w, inflight, ffi.DAOS_OO_RW, True,
            lambda it: (it[0], np.ascontiguousarray(data[it[3]]), None),
            None,
        )

    def read_patches(
        self,
        shape: tuple[int, ...],
        bounds_list: list[tuple[tuple[int, int], ...]],
        dtype=np.complex64,
        batch_size: int = 4,
        workers: int = 8,
    ) -> list[np.ndarray]:
        """Batch-read N-D patches with automatic tile deduplication."""
        if not bounds_list:
            return []
        outputs = [
            np.empty(tuple(b1 - b0 for b0, b1 in bounds), dtype=dtype)
            for bounds in bounds_list
        ]
        tile_specs: dict[tuple[int, ...], tuple[int, ...]] = {}
        tile_targets: dict[tuple[int, ...], list] = {}
        for pi, bounds in enumerate(bounds_list):
            for tile_idx, t_shape, src_sl, dst_sl in self._tiles_for_bounds(shape, bounds):
                tile_specs[tile_idx] = t_shape
                tile_targets.setdefault(tile_idx, []).append((pi, src_sl, dst_sl))

        items = [(k, tile_specs[k], tile_targets[k]) for k in tile_specs]
        inflight = int(os.environ.get("RAW_READ_INFLIGHT", batch_size))
        n_w = int(os.environ.get("RAW_READ_WORKERS", workers))

        def _done(buf, targets):
            for pi, src_sl, dst_sl in targets:
                outputs[pi][dst_sl] = buf[src_sl]

        self._run_sliding_eq(
            items, n_w, inflight, ffi.DAOS_OO_RO, False,
            lambda it: (it[0], np.empty(it[1], dtype=dtype), it[2]),
            _done,
        )
        return outputs


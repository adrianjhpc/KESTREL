"""DAOS pool/container handle broadcast via local2global / global2local.

Allows a single holder process to connect once (`daos_pool_connect` +
`daos_cont_open`), export serialized global handle blobs to a shared file,
and let peer processes/nodes hydrate `zarr_daos.libdaos_store._CTX` locally
without hitting DAOS pool/container service leaders.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _ensure_external_zarr_daos() -> None:
    for var in ("KESTREL_ZARR_DAOS_PATH", "OSTRICH_ZARR_DAOS_PATH", "OSPREY_ZARR_DAOS_PATH"):
        ext = os.environ.get(var)
        if ext and Path(ext).exists() and ext not in sys.path:
            sys.path.insert(0, ext)


def _load_zarr_daos_ctx():
    _ensure_external_zarr_daos()
    from zarr_daos.libdaos_store import _CTX, ffi
    return _CTX, ffi


def _bind_global_api(lib: Any, ffi: Any) -> None:
    if getattr(lib, "_kestrel_global_api_bound", False):
        return
    if hasattr(lib.daos_pool_local2global, "argtypes"):
        lib.daos_pool_local2global.argtypes = [ffi.daos_handle_t, ctypes.POINTER(ffi.d_iov_t)]
        lib.daos_pool_local2global.restype = ctypes.c_int

        lib.daos_pool_global2local.argtypes = [ffi.d_iov_t, ctypes.POINTER(ffi.daos_handle_t)]
        lib.daos_pool_global2local.restype = ctypes.c_int

        lib.daos_cont_local2global.argtypes = [ffi.daos_handle_t, ctypes.POINTER(ffi.d_iov_t)]
        lib.daos_cont_local2global.restype = ctypes.c_int

        lib.daos_cont_global2local.argtypes = [
            ffi.daos_handle_t,
            ffi.d_iov_t,
            ctypes.POINTER(ffi.daos_handle_t),
        ]
        lib.daos_cont_global2local.restype = ctypes.c_int
    try:
        setattr(lib, "_kestrel_global_api_bound", True)
    except Exception:
        pass


def _local2global_bytes(fn: Any, hdl: Any, ffi: Any, label: str) -> bytes:
    iov = ffi.d_iov_t()
    iov.iov_buf = None
    iov.iov_buf_len = 0
    iov.iov_len = 0
    ffi.check_rc(fn(hdl, ctypes.byref(iov)), f"{label}(size)")
    sz = int(iov.iov_buf_len)
    if sz <= 0:
        raise RuntimeError(f"{label} returned zero-length global handle")
    buf = ctypes.create_string_buffer(sz)
    iov.iov_buf = ctypes.cast(buf, ctypes.c_void_p)
    iov.iov_buf_len = sz
    iov.iov_len = 0
    ffi.check_rc(fn(hdl, ctypes.byref(iov)), f"{label}(fill)")
    out_len = int(iov.iov_len) if int(iov.iov_len) > 0 else sz
    return bytes(buf.raw[:out_len])


def export_handles(
    pool: str,
    cont: str,
    *,
    ctx: Any | None = None,
    ffi: Any | None = None,
) -> dict[str, Any]:
    """Connect `_CTX` to `(pool, cont)` and export base64 global handle blobs."""
    if ctx is None or ffi is None:
        ctx, ffi = _load_zarr_daos_ctx()

    # Connect once (cannot be nested inside ctx.executor because max_workers=1)
    ctx.ensure_open(pool, cont)

    def _export() -> tuple[bytes, bytes]:
        _bind_global_api(ffi.libdaos, ffi)
        pool_bytes = _local2global_bytes(
            ffi.libdaos.daos_pool_local2global, ctx.poh, ffi, "daos_pool_local2global"
        )
        cont_bytes = _local2global_bytes(
            ffi.libdaos.daos_cont_local2global, ctx.coh, ffi, "daos_cont_local2global"
        )
        return pool_bytes, cont_bytes

    pool_bytes, cont_bytes = ctx.executor.submit(_export).result()
    return {
        "pool": pool,
        "cont": cont,
        "pool_glob_b64": base64.b64encode(pool_bytes).decode("ascii"),
        "cont_glob_b64": base64.b64encode(cont_bytes).decode("ascii"),
        "pool_glob_bytes": len(pool_bytes),
        "cont_glob_bytes": len(cont_bytes),
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }


def hydrate_handles(
    pool: str,
    cont: str,
    payload: dict[str, Any],
    *,
    ctx: Any | None = None,
    ffi: Any | None = None,
) -> bool:
    """Hydrate `_CTX` from exported global handle blobs without pool/cont RPCs."""
    if payload.get("pool") != pool or payload.get("cont") != cont:
        return False
    pool_b64 = payload.get("pool_glob_b64")
    cont_b64 = payload.get("cont_glob_b64")
    if not pool_b64 or not cont_b64:
        return False

    pool_bytes = base64.b64decode(pool_b64)
    cont_bytes = base64.b64decode(cont_b64)

    if ctx is None or ffi is None:
        ctx, ffi = _load_zarr_daos_ctx()

    def _hydrate() -> bool:
        _bind_global_api(ffi.libdaos, ffi)
        if not ctx.initialized:
            ffi.check_rc(ffi.libdaos.daos_init(), "daos_init")
            ctx.oc_s1 = ffi.resolve_oclass("S1")
            ctx.oc_kv = ffi.resolve_oclass(os.environ.get("ZARR_DAOS_KV_OCLASS", "S8"))
            ctx.oc_arr = ffi.resolve_oclass(os.environ.get("ZARR_DAOS_ARRAY_OCLASS", "S1"))
            ctx.oc_sx = ffi.resolve_oclass("SX")
            ctx.initialized = True

        if ctx.pool_name == pool and ctx.cont_name == cont and ctx.coh.value != ffi.DAOS_HDL_INVAL:
            return bool(getattr(ctx, "_kestrel_hydrated", None) == (pool, cont))

        if ctx.coh.value != ffi.DAOS_HDL_INVAL:
            ffi.libdaos.daos_cont_close(ctx.coh, None)
            ctx.coh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        if ctx.poh.value != ffi.DAOS_HDL_INVAL and ctx.pool_name != pool:
            ffi.libdaos.daos_pool_disconnect(ctx.poh, None)
            ctx.poh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)

        if ctx.poh.value == ffi.DAOS_HDL_INVAL:
            p_buf = ctypes.create_string_buffer(pool_bytes, len(pool_bytes))
            p_iov = ffi.d_iov_t()
            p_iov.iov_buf = ctypes.cast(p_buf, ctypes.c_void_p)
            p_iov.iov_buf_len = len(pool_bytes)
            p_iov.iov_len = len(pool_bytes)
            poh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
            ffi.check_rc(
                ffi.libdaos.daos_pool_global2local(p_iov, ctypes.byref(poh)),
                "daos_pool_global2local",
            )
            ctx.poh = poh
            ctx.pool_name = pool

        c_buf = ctypes.create_string_buffer(cont_bytes, len(cont_bytes))
        c_iov = ffi.d_iov_t()
        c_iov.iov_buf = ctypes.cast(c_buf, ctypes.c_void_p)
        c_iov.iov_buf_len = len(cont_bytes)
        c_iov.iov_len = len(cont_bytes)
        coh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        ffi.check_rc(
            ffi.libdaos.daos_cont_global2local(ctx.poh, c_iov, ctypes.byref(coh)),
            "daos_cont_global2local",
        )
        ctx.coh = coh
        ctx.cont_name = cont
        setattr(ctx, "_kestrel_hydrated", (pool, cont))
        return True

    return bool(ctx.executor.submit(_hydrate).result())


def maybe_hydrate_from_env(
    pool: str,
    cont: str,
    *,
    ctx: Any | None = None,
    ffi: Any | None = None,
) -> bool:
    """Hydrate `_CTX` if `KESTREL_DAOS_HANDLE_FILE` is set; fallback cleanly on error."""
    handle_file = os.environ.get("KESTREL_DAOS_HANDLE_FILE", "").strip()
    if not handle_file:
        return False
    p = Path(handle_file)
    if not p.exists():
        return False
    try:
        payload = json.loads(p.read_text())
        return hydrate_handles(pool, cont, payload, ctx=ctx, ffi=ffi)
    except Exception as exc:
        print(
            f"[kestrel] Warning: DAOS global2local hydration failed ({exc}); "
            "falling back to standard pool_connect/cont_open.",
            file=sys.stderr,
        )
        return False


def serve_handle_file(pool: str, cont: str, handle_file: str | Path) -> None:
    """Connect once, atomically publish global handles, and hold alive until SIGTERM/SIGINT."""
    hpath = Path(handle_file)
    hpath.parent.mkdir(parents=True, exist_ok=True)
    stop_evt = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_evt.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    t0 = time.perf_counter()
    payload = export_handles(pool, cont)
    open_s = time.perf_counter() - t0

    tmp_path = hpath.with_suffix(hpath.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload))
    os.replace(tmp_path, hpath)

    print(
        json.dumps(
            {
                "mode": "daos-handle-serve",
                "host": payload["host"],
                "pid": payload["pid"],
                "pool": pool,
                "cont": cont,
                "open_s": round(open_s, 4),
                "pool_glob_bytes": payload["pool_glob_bytes"],
                "cont_glob_bytes": payload["cont_glob_bytes"],
                "handle_file": str(hpath),
            }
        ),
        flush=True,
    )

    try:
        while not stop_evt.is_set():
            stop_evt.wait(timeout=1.0)
    finally:
        try:
            hpath.unlink(missing_ok=True)
        except Exception:
            pass

"""Two-node cold-read & scale benchmark harness for KESTREL MRI TensorStores.

Designed for HPC storage comparisons across h5-posix, zarr-posix, zarr-daos, and raw-daos:
  1. Write phase (NODE_W): streams a multi-GB 6D 4D-Flow synthetic k-space tensor
     (venc, phase, coil, kz, ky, kx) into a TensorStore one tile/slab at a time.
  2. Cold-read phase (NODE_R): opens the existing TensorStore read-only across 1..N
     Slurm ranks (SLURM_PROCID / SLURM_NTASKS) and benchmarks:
       - Sequential slab-parallel reconstruction (streaming IFFT + RSS coil combine)
       - Random spatial-patch batching via read_patches() (AI / iterative solver I/O)
"""
from __future__ import annotations

from kestrel.storage.daos_handles import maybe_hydrate_from_env, serve_handle_file

import argparse
import itertools
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from kestrel.ledger import ScanLedger
from kestrel.solvers.base import SPATIAL_K_AXES, get_solver
from kestrel.storage import (
    H5PosixStore,
    RawDaosStore,
    TensorSpec,
    TensorStore,
    ZarrDaosStore,
    ZarrPosixStore,
)

# Presets for 6D 4D-Flow MRI: (venc, phase, coil, kz, ky, kx) complex64 (8 B/elem)
FLOW4D_PRESETS: dict[str, tuple[int, int, int, int, int, int]] = {
    "small": (4, 8, 8, 8, 64, 64),       # ~64 MiB  (fast smoke test)
    "medium": (4, 20, 16, 16, 128, 128),  # 2.5 GiB  (single-scan 4D Flow)
    "large": (4, 25, 16, 32, 192, 192),   # 14.1 GiB (high-res 4D Flow, beats RAM cache)
    "xlarge": (4, 25, 24, 48, 256, 256),  # 56.25 GiB (multi-node stress)
}

AXES_6D = ("venc", "phase", "coil", "kz", "ky", "kx")


def parse_shape(shape_str: str | None, preset: str) -> tuple[int, ...]:
    if shape_str:
        dims = tuple(int(x.strip()) for x in shape_str.split(",") if x.strip())
        if len(dims) != 6:
            raise ValueError(f"--shape must have 6 dims (venc,phase,coil,kz,ky,kx), got {dims}")
        return dims
    return FLOW4D_PRESETS[preset]


def _build_spec(shape: tuple[int, ...], tile_spatial: int = 0) -> TensorSpec:
    n_v, n_p, n_c, n_z, n_y, n_x = shape
    cy = min(n_y, tile_spatial) if tile_spatial > 0 else n_y
    cx = min(n_x, tile_spatial) if tile_spatial > 0 else n_x
    return TensorSpec(
        shape=shape,
        chunk_shape=(1, 1, n_c, n_z, cy, cx),
        axes=AXES_6D,
        dtype="complex64",
        metadata={"benchmark": "flow_4d_synthetic"},
    )


def _load_or_build_spec(
    out_dir: Path,
    run_id: str,
    backend: str,
    shape: tuple[int, ...],
    tile_spatial: int = 0,
) -> TensorSpec:
    write_meta = out_dir / f"{run_id}_{backend}_write_r0.json"
    if write_meta.exists():
        w = json.loads(write_meta.read_text()).get("write", {})
        if "shape" in w and "chunk_shape" in w:
            return TensorSpec(
                shape=tuple(int(x) for x in w["shape"]),
                chunk_shape=tuple(int(x) for x in w["chunk_shape"]),
                axes=AXES_6D,
                dtype="complex64",
                metadata={"benchmark": "flow_4d_synthetic"},
            )
    return _build_spec(shape, tile_spatial)


def make_bench_store(
    backend: str,
    store_dir: Path,
    pool: str | None = None,
    cont: str | None = None,
    prefix: str = "kestrel_bench",
    spec: TensorSpec | None = None,
) -> TensorStore:
    if backend == "zarr-posix":
        return ZarrPosixStore(store_dir, spec=spec)
    if backend == "h5-posix":
        return H5PosixStore(store_dir, spec=spec)
    if backend == "raw-daos":
        if not pool or not cont:
            raise ValueError("raw-daos requires --daos-pool and --daos-cont")
        return RawDaosStore(pool=pool, cont=cont, prefix=prefix, spec=spec)
    if backend == "zarr-daos":
        if not pool or not cont:
            raise ValueError("zarr-daos requires --daos-pool and --daos-cont")
        return ZarrDaosStore(pool=pool, cont=cont, prefix=prefix, spec=spec)
    raise ValueError(f"Unsupported backend: {backend}")


def _rank_info(rank_arg: int | None, world_arg: int | None) -> tuple[int, int]:
    rank = rank_arg if rank_arg is not None else int(os.environ.get("SLURM_PROCID", "0"))
    world = world_arg if world_arg is not None else int(os.environ.get("SLURM_NTASKS", "1"))
    return rank, max(1, world)


def _synth_slab(shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Fast deterministic complex64 slab generator (avoids slow RNG bottleneck)."""
    rng = np.random.default_rng(seed)
    # Generate compact 1D/2D basis and broadcast to keep CPU generation >> I/O speed
    n_c, n_z, n_y, n_x = shape
    re = rng.standard_normal((n_c, n_z, 1, n_x), dtype=np.float32)
    im = rng.standard_normal((1, 1, n_y, n_x), dtype=np.float32)
    return (np.broadcast_to(re, shape) + 1j * np.broadcast_to(im, shape)).astype(np.complex64)


def run_bench_write(
    store: TensorStore,
    shape: tuple[int, int, int, int, int, int],
    *,
    tile_spatial: int = 0,
    write_threads: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Create a 6D 4D-Flow TensorStore and stream-write all (venc, phase) slabs."""
    n_v, n_p, n_c, n_z, n_y, n_x = shape
    cy = min(n_y, tile_spatial) if tile_spatial > 0 else n_y
    cx = min(n_x, tile_spatial) if tile_spatial > 0 else n_x
    chunk_shape = (1, 1, n_c, n_z, cy, cx)

    spec = TensorSpec(
        shape=shape,
        chunk_shape=chunk_shape,
        axes=AXES_6D,
        dtype="complex64",
        metadata={"benchmark": "flow_4d_synthetic"},
    )

    slabs = list(itertools.product(range(n_v), range(n_p)))
    # Pre-build one prototype slab per venc so write timing measures storage, not RNG
    proto = [_synth_slab((n_c, n_z, n_y, n_x), seed + v) for v in range(n_v)]

    # HDF5 file handles are not thread-safe for concurrent writes
    eff_threads = 1 if store.backend_name == "h5-posix" else max(1, write_threads)

    t_wall0 = time.perf_counter()
    hydrated = False
    with store:
        t_open0 = time.perf_counter()
        if store.backend_name in ("raw-daos", "zarr-daos"):
            p_name = getattr(store, "pool", None) or getattr(store, "_pool", None)
            c_name = getattr(store, "cont", None) or getattr(store, "_cont", None)
            if p_name and c_name:
                hydrated = maybe_hydrate_from_env(p_name, c_name)
        store.create(spec)
        open_s = time.perf_counter() - t_open0

        def _write_one(vp: tuple[int, int]) -> None:
            v, p = vp
            region = (
                slice(v, v + 1),
                slice(p, p + 1),
                slice(None),
                slice(None),
                slice(None),
                slice(None),
            )
            store.write_region(region, proto[v][np.newaxis, np.newaxis, ...])

        if eff_threads == 1:
            for vp in slabs:
                _write_one(vp)
        else:
            with ThreadPoolExecutor(max_workers=eff_threads) as ex:
                list(ex.map(_write_one, slabs))

    wall_s = time.perf_counter() - t_wall0
    io_s = max(0.0, wall_s - open_s)
    stats = store.stats.to_dict()
    total_mib = spec.nbytes / (1024**2)
    return {
        "mode": "write",
        "host": socket.gethostname(),
        "backend": store.backend_name,
        "shape": list(shape),
        "chunk_shape": list(chunk_shape),
        "total_gib": round(spec.gib, 3),
        "write_threads": eff_threads,
        "handle_bcast": hydrated,
        "open_s": round(open_s, 4),
        "write_io_s": round(io_s, 4),
        "wall_s": round(wall_s, 4),
        "write_io_mib_s": round(total_mib / io_s if io_s > 0 else 0.0, 2),
        "eff_write_mib_s": round(total_mib / wall_s if wall_s > 0 else 0.0, 2),
        "store_stats": stats,
    }


def run_bench_read(
    store: TensorStore,
    *,
    solver_name: str = "rss_ifft",
    skip_fft: bool = False,
    skip_seq: bool = False,
    n_patches: int = 64,
    patch_size: int = 32,
    read_threads: int = 1,
    seq_batch: int = 0,
    rank: int = 0,
    world: int = 1,
    seed: int = 123,
) -> dict[str, Any]:
    """Open an existing 6D store cold and benchmark slab streaming + random patch I/O."""
    solver = get_solver(solver_name)
    # HDF5 file handles are not thread-safe for concurrent reads
    eff_threads = 1 if store.backend_name == "h5-posix" else max(1, read_threads)
    # Batch multiple slabs into one read_patches() call for raw-daos so DAOSRawTensor's
    # internal sliding-window EQ pipelines all tiles without nested thread-pool contention.
    if seq_batch > 0:
        eff_seq_batch = seq_batch
    elif hasattr(store, "iter_read_regions"):
        # 0 = continuous zero-barrier streaming across all slabs
        eff_seq_batch = 0
    else:
        eff_seq_batch = 1

    t_wall0 = time.perf_counter()
    hydrated = False
    with store:
        t_open0 = time.perf_counter()
        if store.backend_name in ("raw-daos", "zarr-daos"):
            p_name = getattr(store, "pool", None) or getattr(store, "_pool", None)
            c_name = getattr(store, "cont", None) or getattr(store, "_cont", None)
            if p_name and c_name:
                hydrated = maybe_hydrate_from_env(p_name, c_name)
        store.open(mode="r")
        open_s = time.perf_counter() - t_open0
        spec = store.spec
        n_v, n_p, n_c, n_z, n_y, n_x = spec.shape
        inner_axes = tuple(ax for ax in spec.axes if ax == "coil" or ax in SPATIAL_K_AXES)

        # 1. Sequential slab-parallel read (+ optional FFT recon)
        seq_bytes = 0
        seq_s = 0.0
        checksum = 0.0
        my_slabs: list[tuple[int, int]] = []
        if not skip_seq:
            all_slabs = list(itertools.product(range(n_v), range(n_p)))
            my_slabs = [vp for idx, vp in enumerate(all_slabs) if idx % world == rank]

            def _score_kblock(kblock: np.ndarray) -> tuple[int, float]:
                if not skip_fft:
                    img, _ = solver.reconstruct(kblock, inner_axes)
                    chk = float(img.mean())
                else:
                    chk = float(np.abs(kblock[0, 0, 0, 0]))
                return int(kblock.nbytes), chk

            def _read_one_slab(vp: tuple[int, int]) -> tuple[int, float]:
                v, p = vp
                region = (v, p, slice(None), slice(None), slice(None), slice(None))
                return _score_kblock(store.read_region(region))

            t_seq0 = time.perf_counter()
            if eff_seq_batch == 0 and hasattr(store, "iter_read_regions"):
                all_regions = [
                    (v, p, slice(None), slice(None), slice(None), slice(None))
                    for v, p in my_slabs
                ]
                max_inflight = int(os.environ.get("RAW_STREAM_SLABS", str(max(12, eff_threads + 4))))
                chks = [0.0] * len(my_slabs)
                if skip_fft or eff_threads == 1:
                    for idx, kb in store.iter_read_regions(all_regions, max_inflight=max_inflight):
                        nb, chk = _score_kblock(kb)
                        seq_bytes += nb
                        chks[idx] = chk
                        kb = None
                else:
                    pending_futs: list[tuple[int, Any]] = []
                    with ThreadPoolExecutor(max_workers=eff_threads) as ex:
                        for idx, kb in store.iter_read_regions(all_regions, max_inflight=max_inflight):
                            pending_futs.append((idx, ex.submit(_score_kblock, kb)))
                            kb = None
                            if len(pending_futs) >= eff_threads * 2:
                                p_idx, fut = pending_futs.pop(0)
                                nb, chk = fut.result()
                                seq_bytes += nb
                                chks[p_idx] = chk
                        for p_idx, fut in pending_futs:
                            nb, chk = fut.result()
                            seq_bytes += nb
                            chks[p_idx] = chk
                checksum = float(sum(chks))
            elif store.backend_name == "raw-daos" or eff_seq_batch > 1:
                # Single outer thread feeds batched regions into store.read_patches() so
                # raw-daos owns all internal EQ worker threads with zero nested pool contention.
                for b0 in range(0, len(my_slabs), eff_seq_batch):
                    batch_regions = [
                        (v, p, slice(None), slice(None), slice(None), slice(None))
                        for v, p in my_slabs[b0 : b0 + eff_seq_batch]
                    ]
                    kblocks = store.read_patches(batch_regions)
                    if not skip_fft and eff_threads > 1:
                        with ThreadPoolExecutor(max_workers=eff_threads) as ex:
                            for nb, chk in ex.map(_score_kblock, kblocks):
                                seq_bytes += nb
                                checksum += chk
                    else:
                        for kb in kblocks:
                            nb, chk = _score_kblock(kb)
                            seq_bytes += nb
                            checksum += chk
                        kb = None
                    # Drop batch refs before next read_patches() so DAOSRawTensor's
                    # refcount-safe output pool recycles the pre-faulted slab buffers.
                    kblocks = None
            elif eff_threads == 1:
                for vp in my_slabs:
                    nb, chk = _read_one_slab(vp)
                    seq_bytes += nb
                    checksum += chk
            else:
                with ThreadPoolExecutor(max_workers=eff_threads) as ex:
                    for nb, chk in ex.map(_read_one_slab, my_slabs):
                        seq_bytes += nb
                        checksum += chk
            seq_s = time.perf_counter() - t_seq0

        # 2. Random spatial patch batching via read_patches() (simulates AI/iterative I/O)
        patch_s = 0.0
        patch_bytes = 0
        if n_patches > 0:
            rng = np.random.default_rng(seed + rank)
            py = min(patch_size, n_y)
            px = min(patch_size, n_x)
            regions = []
            for _ in range(n_patches):
                v = int(rng.integers(0, n_v))
                p = int(rng.integers(0, n_p))
                y0 = int(rng.integers(0, max(1, n_y - py + 1)))
                x0 = int(rng.integers(0, max(1, n_x - px + 1)))
                regions.append((v, p, slice(None), slice(None), slice(y0, y0 + py), slice(x0, x0 + px)))

            t_p0 = time.perf_counter()
            # raw-daos deduplicates overlapping tiles and runs internal async EQ workers
            # across the entire batch in a single read_patches() call.
            if eff_threads == 1 or store.backend_name == "raw-daos":
                patches = store.read_patches(regions)
            else:
                with ThreadPoolExecutor(max_workers=eff_threads) as ex:
                    patches = list(ex.map(store.read_region, regions))
            patch_s = time.perf_counter() - t_p0
            patch_bytes = sum(int(arr.nbytes) for arr in patches)

    wall_s = time.perf_counter() - t_wall0
    stats = store.stats.to_dict()
    seq_mib = seq_bytes / (1024**2)
    patch_mib = patch_bytes / (1024**2)

    return {
        "mode": "read",
        "host": socket.gethostname(),
        "rank": rank,
        "world": world,
        "read_threads": eff_threads,
        "seq_batch": eff_seq_batch,
        "handle_bcast": hydrated,
        "backend": store.backend_name,
        "shape": list(spec.shape),
        "chunk_shape": list(spec.chunk_shape),
        "slabs_read": len(my_slabs),
        "skip_fft": skip_fft,
        "skip_seq": skip_seq,
        "open_s": round(open_s, 4),
        "seq_mib": round(seq_mib, 3),
        "seq_s": round(seq_s, 4),
        "seq_mib_s": round(seq_mib / seq_s if seq_s > 0 else 0.0, 2),
        "n_patches": n_patches,
        "patch_mib": round(patch_mib, 3),
        "patch_s": round(patch_s, 4),
        "patch_mib_s": round(patch_mib / patch_s if patch_s > 0 else 0.0, 2),
        "wall_s": round(wall_s, 4),
        "checksum": round(checksum, 6),
        "store_stats": stats,
    }


def _result_stem(run_id: str, backend: str, mode: str, tag: str = "") -> str:
    return f"{run_id}_{backend}_{mode}_{tag}" if tag else f"{run_id}_{backend}_{mode}"


def aggregate_bench_reads(
    out_dir: Path,
    run_id: str,
    backend: str,
    tag: str = "",
) -> dict[str, Any]:
    """Aggregate per-rank cold-read JSON files into multi-rank effective throughput."""
    stem = _result_stem(run_id, backend, "read", tag)
    files = sorted(out_dir.glob(f"{stem}_r*.json"))
    reads = [json.loads(p.read_text())["read"] for p in files if "read" in json.loads(p.read_text())]
    if not reads:
        raise FileNotFoundError(f"No read benchmark files matching {out_dir / f'{stem}_r*.json'}")

    agg_seq_mib = sum(float(r.get("seq_mib", 0.0)) for r in reads)
    max_seq_s = max(float(r.get("seq_s", 0.0)) for r in reads)
    agg_seq_mib_s = agg_seq_mib / max_seq_s if max_seq_s > 0 else 0.0

    agg_patch_mib = sum(float(r.get("patch_mib", 0.0)) for r in reads)
    max_patch_s = max(float(r.get("patch_s", 0.0)) for r in reads)
    agg_patch_mib_s = agg_patch_mib / max_patch_s if max_patch_s > 0 else 0.0

    max_open_s = max(float(r.get("open_s", 0.0)) for r in reads)
    max_wall_s = max(float(r.get("wall_s", 0.0)) for r in reads)
    read_threads = max(int(r.get("read_threads", 1)) for r in reads)
    agg_total_mib = agg_seq_mib + agg_patch_mib
    max_phase_s = max_seq_s + max_patch_s
    if agg_seq_mib > 0 and agg_patch_mib == 0:
        agg_read_mib_s = agg_seq_mib_s
    elif agg_patch_mib > 0 and agg_seq_mib == 0:
        agg_read_mib_s = agg_patch_mib_s
    else:
        agg_read_mib_s = agg_total_mib / max_phase_s if max_phase_s > 0 else 0.0

    return {
        "mode": "agg",
        "backend": backend,
        "run_id": run_id,
        "tag": tag or "read",
        "ranks": len(reads),
        "read_threads": read_threads,
        "max_open_s": round(max_open_s, 4),
        "agg_seq_mib": round(agg_seq_mib, 2),
        "max_seq_s": round(max_seq_s, 4),
        "agg_seq_mib_s": round(agg_seq_mib_s, 2),
        "agg_patch_mib": round(agg_patch_mib, 2),
        "max_patch_s": round(max_patch_s, 4),
        "agg_patch_mib_s": round(agg_patch_mib_s, 2),
        "agg_read_mib_s": round(agg_read_mib_s, 2),
        "max_wall_s": round(max_wall_s, 4),
    }


def add_bench_subparser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("bench", help="Run multi-node cold-read & scale 4D-Flow storage benchmark")
    p.add_argument(
        "--mode",
        choices=["write", "read", "all", "agg", "daos-handle-serve"],
        required=True,
    )
    p.add_argument("--backend", choices=["zarr-posix", "h5-posix", "zarr-daos", "raw-daos"], required=True)
    p.add_argument("--output", required=True, help="Directory for POSIX stores and benchmark JSON results")
    p.add_argument("--run-id", default="bench0", help="Unique run ID shared between writer and cold readers")
    p.add_argument("--tag", default="", help="Optional phase tag (e.g. 'seq', 'patch') to isolate cold passes")
    p.add_argument("--preset", choices=sorted(FLOW4D_PRESETS), default="medium")
    p.add_argument("--shape", default=None, help="Explicit 6D shape: venc,phase,coil,kz,ky,kx")
    p.add_argument("--tile-spatial", type=int, default=0, help="Spatial (ky,kx) tile size; 0=full plane")
    p.add_argument("--write-threads", type=int, default=1, help="Writer threads (DAOS/Zarr only)")
    p.add_argument("--read-threads", type=int, default=1, help="Reader threads per process (DAOS/Zarr only)")
    p.add_argument(
        "--seq-batch",
        type=int,
        default=0,
        help="Slabs per batched read_patches() call in sequential pass (0=auto: zero-barrier streaming for raw-daos, 1 otherwise)",
    )
    p.add_argument("--solver", default="rss_ifft")
    p.add_argument("--skip-fft", action="store_true", help="Pure I/O cold-read (skip FFT compute)")
    p.add_argument("--skip-seq", action="store_true", help="Skip sequential slab read (cold random-patch pass)")
    p.add_argument("--patches", type=int, default=64, help="Number of random read_patches() calls")
    p.add_argument("--patch-size", type=int, default=32, help="Spatial patch edge size (pixels)")
    p.add_argument("--rank", type=int, default=None, help="Override SLURM_PROCID")
    p.add_argument("--world", type=int, default=None, help="Override SLURM_NTASKS")
    p.add_argument("--ledger", default="kestrel_state.db")
    p.add_argument("--daos-pool", default=None)
    p.add_argument("--daos-cont", default=None)
    p.add_argument("--daos-prefix", default="kestrel_bench")
    p.add_argument(
        "--handle-file",
        default=None,
        help="Path for exported DAOS global handle JSON (used by --mode daos-handle-serve)",
    )


def cmd_bench(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (args.tag or "").strip()

    if args.mode == "daos-handle-serve":
        if not args.daos_pool or not args.daos_cont:
            raise ValueError("--mode daos-handle-serve requires --daos-pool and --daos-cont")
        hfile = Path(args.handle_file) if args.handle_file else (out_dir / f"{args.run_id}_daos_handles.json")
        serve_handle_file(args.daos_pool, args.daos_cont, hfile)
        return

    if args.mode == "agg":
        summary = aggregate_bench_reads(out_dir, args.run_id, args.backend, tag=tag)
        agg_path = out_dir / f"{_result_stem(args.run_id, args.backend, 'agg', tag)}.json"
        agg_path.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        if args.ledger:
            scan_key = f"bench/{args.run_id}/{tag or 'read'}"
            ledger_metrics = {
                "timings_s": {"total": summary["max_wall_s"]},
                "io": {
                    "total": {
                        "write_mib_s": 0.0,
                        "read_mib_s": summary["agg_read_mib_s"],
                    }
                },
                "bench": {"agg": summary},
            }
            ScanLedger(args.ledger).upsert(
                scan_key, f"bench_{args.preset}", args.backend, args.solver, "done", metrics=ledger_metrics
            )
        return

    store_dir = out_dir / f"{args.run_id}_{args.backend}" / "kspace"
    prefix = f"{args.daos_prefix}/{args.run_id}/kspace"
    shape = parse_shape(args.shape, args.preset)
    rank, world = _rank_info(args.rank, args.world)

    results: dict[str, Any] = {}
    if args.mode in ("write", "all"):
        st_w = make_bench_store(args.backend, store_dir, args.daos_pool, args.daos_cont, prefix)
        results["write"] = run_bench_write(
            st_w,
            shape,
            tile_spatial=args.tile_spatial,
            write_threads=args.write_threads,
        )
        print(json.dumps(results["write"]))

    if args.mode in ("read", "all"):
        read_spec = (
            _load_or_build_spec(out_dir, args.run_id, args.backend, shape, args.tile_spatial)
            if args.backend == "raw-daos"
            else None
        )
        st_r = make_bench_store(
            args.backend, store_dir, args.daos_pool, args.daos_cont, prefix, spec=read_spec
        )
        results["read"] = run_bench_read(
            st_r,
            solver_name=args.solver,
            skip_fft=args.skip_fft,
            skip_seq=args.skip_seq,
            n_patches=args.patches,
            patch_size=args.patch_size,
            read_threads=args.read_threads,
            seq_batch=args.seq_batch,
            rank=rank,
            world=world,
        )
        print(json.dumps(results["read"]))

    # Save per-rank JSON result for easy multi-rank aggregation
    stem = _result_stem(args.run_id, args.backend, args.mode, tag)
    res_path = out_dir / f"{stem}_r{rank}.json"
    res_path.write_text(json.dumps(results, indent=2))

    # Log wall-clock write and single-rank read to SQLite ledger (multi-rank read is updated by --mode agg)
    if rank == 0 and args.ledger and not (args.mode == "read" and world > 1):
        phase_label = tag or args.mode
        scan_key = f"bench/{args.run_id}/{phase_label}"
        w_res = results.get("write", {})
        r_res = results.get("read", {})
        write_mib_s = float(w_res.get("eff_write_mib_s", 0.0))
        if r_res:
            seq_mib = float(r_res.get("seq_mib", 0.0))
            patch_mib = float(r_res.get("patch_mib", 0.0))
            if seq_mib > 0 and patch_mib == 0:
                read_mib_s = float(r_res.get("seq_mib_s", 0.0))
            elif patch_mib > 0 and seq_mib == 0:
                read_mib_s = float(r_res.get("patch_mib_s", 0.0))
            else:
                dt = float(r_res.get("seq_s", 0.0)) + float(r_res.get("patch_s", 0.0))
                read_mib_s = round((seq_mib + patch_mib) / dt, 2) if dt > 0 else 0.0
        else:
            read_mib_s = 0.0
        tot_wall = float(w_res.get("wall_s", 0.0)) + float(r_res.get("wall_s", 0.0))
        ledger_metrics = {
            "timings_s": {"total": round(tot_wall, 4)},
            "io": {
                "total": {
                    "write_mib_s": write_mib_s,
                    "read_mib_s": read_mib_s,
                }
            },
            "bench": results,
        }
        ScanLedger(args.ledger).upsert(
            scan_key, f"bench_{args.preset}", args.backend, args.solver, "done", metrics=ledger_metrics
        )

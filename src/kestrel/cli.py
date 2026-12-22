"""KESTREL command-line interface."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from kestrel.bench import add_bench_subparser, cmd_bench
from kestrel.config import list_profiles, load_profile, profile_shell_exports
from kestrel.ingest.local import LocalIngestAdapter
from kestrel.ingest.ismrmrd import IsmrmrdIngestAdapter
from kestrel.ledger import ScanLedger
from kestrel.solvers.base import list_solvers
from kestrel.stages.stage0_prep import run_stage0_prep
from kestrel.stages.stage1_recon import run_stage1_recon
from kestrel.stages.stage2_analyze import run_stage2_analyze
from kestrel.storage import H5PosixStore, RawDaosStore, StoreStats, TensorStore, ZarrDaosStore, ZarrPosixStore


def _make_store(
    backend: str,
    root: Path,
    name: str,
    pool: str | None = None,
    cont: str | None = None,
    prefix: str = "kestrel",
) -> TensorStore:
    if backend == "zarr-posix":
        return ZarrPosixStore(root / name)
    if backend == "raw-daos":
        if not pool or not cont:
            raise ValueError("raw-daos backend requires --daos-pool and --daos-cont.")
        return RawDaosStore(pool=pool, cont=cont, prefix=f"{prefix}/{name}")
    if backend == "h5-posix":
        return H5PosixStore(root / name)
    if backend == "zarr-daos":
        if not pool or not cont:
            raise ValueError("zarr-daos backend requires --daos-pool and --daos-cont.")
        return ZarrDaosStore(pool=pool, cont=cont, prefix=f"{prefix}/{name}")
    raise ValueError(f"Unsupported backend: {backend}")


def cmd_run(args: argparse.Namespace) -> None:
    prof = load_profile(args.profile)
    backend = args.backend or str(prof.storage.get("default_backend", "zarr-posix"))
    solver = args.solver or str(prof.stage1.get("solver", "rss_ifft"))
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = ScanLedger(args.ledger)

    adapter_name = str(prof.ingest.get("adapter", "local"))
    adapter = IsmrmrdIngestAdapter() if adapter_name == "ismrmrd" else LocalIngestAdapter()
    records = adapter.discover(
        args.input,
        modality=prof.modality,
        filename_like=args.pattern or prof.ingest.get("filename_like"),
        limit=args.limit,
    )
    if not records:
        raise SystemExit(f"No matching scans found in {args.input}")

    axes = tuple(prof.ingest["axes"]) if "axes" in prof.ingest else None
    chunk_axes = prof.storage.get("chunk_axes")

    for rec in records:
        scan_dir = out_dir / rec.scan_key.replace("/", "_")
        prefix = f"{args.daos_prefix}/{rec.scan_key}"
        ledger.upsert(rec.scan_key, prof.name, backend, solver, "running")
        try:
            t_total = time.perf_counter()
            with (
                _make_store(backend, scan_dir, "kspace", args.daos_pool, args.daos_cont, prefix) as k_st,
                _make_store(backend, scan_dir, "csm", args.daos_pool, args.daos_cont, prefix) as csm_st,
                _make_store(backend, scan_dir, "recon", args.daos_pool, args.daos_cont, prefix) as r_st,
            ):
                t0 = time.perf_counter()
                adapter.ingest_to_store(rec, k_st, axes=axes, chunk_axes=chunk_axes)
                t_ingest = time.perf_counter() - t0

                t0 = time.perf_counter()
                csm_spec = run_stage0_prep(k_st, csm_st, prof) if prof.stage0.get("enabled", True) else None
                t_s0 = time.perf_counter() - t0

                t0 = time.perf_counter()
                run_stage1_recon(
                    k_st, r_st, prof,
                    csm_store=csm_st if csm_spec is not None else None,
                    solver_name=solver,
                )
                t_s1 = time.perf_counter() - t0

                t0 = time.perf_counter()
                metrics = run_stage2_analyze(r_st)
                t_s2 = time.perf_counter() - t0

                active_stores = [k_st, r_st] + ([csm_st] if csm_spec is not None else [])
                io_summary = {
                    "total": StoreStats.merge([s.stats for s in active_stores]).to_dict(),
                    "kspace": k_st.stats.to_dict(),
                    "recon": r_st.stats.to_dict(),
                }
                if csm_spec is not None:
                    io_summary["csm"] = csm_st.stats.to_dict()

            metrics["timings_s"] = {
                "ingest": round(t_ingest, 4),
                "stage0": round(t_s0, 4),
                "stage1": round(t_s1, 4),
                "stage2": round(t_s2, 4),
                "total": round(time.perf_counter() - t_total, 4),
            }
            metrics["io"] = io_summary

            ledger.upsert(rec.scan_key, prof.name, backend, solver, "done", metrics=metrics)
            print(json.dumps({"scan_key": rec.scan_key, "backend": backend, "status": "done", "metrics": metrics}))
        except Exception:
            ledger.upsert(rec.scan_key, prof.name, backend, solver, "failed")
            raise


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="kestrel", description="HPC MRI reconstruction pipeline on DAOS/Zarr")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("profiles", help="List available MRI profiles")
    sub.add_parser("solvers", help="List registered reconstruction solvers")

    p_env = sub.add_parser("profile-env", help="Emit PROF_* shell exports for Slurm")
    p_env.add_argument("profile")

    p_stat = sub.add_parser("status", help="Show recent scans from the SQLite ledger")
    p_stat.add_argument("--ledger", default="kestrel_state.db")
    p_stat.add_argument("--table", action="store_true", help="Print compact I/O benchmark table")

    p_run = sub.add_parser("run", help="Run ingest -> stage0 -> stage1 -> stage2")
    p_run.add_argument("--profile", required=True)
    p_run.add_argument("--input", required=True, help="Directory of raw k-space files")
    p_run.add_argument("--output", required=True, help="Output directory (for zarr-posix or logs)")
    p_run.add_argument("--backend", choices=["zarr-posix", "zarr-daos", "raw-daos", "h5-posix"], default=None)
    p_run.add_argument("--solver", default=None)
    p_run.add_argument("--pattern", default=None, help="Override filename glob pattern (e.g. '*.npy')")
    p_run.add_argument("--limit", type=int, default=200)
    p_run.add_argument("--ledger", default="kestrel_state.db")
    p_run.add_argument("--daos-pool", default=None)
    p_run.add_argument("--daos-cont", default=None)
    p_run.add_argument("--daos-prefix", default="kestrel")

    add_bench_subparser(sub)

    args = p.parse_args(argv)
    if args.cmd == "profiles":
        print("\n".join(list_profiles()))
    elif args.cmd == "solvers":
        print("\n".join(list_solvers()))
    elif args.cmd == "profile-env":
        print(profile_shell_exports(load_profile(args.profile)))
    elif args.cmd == "status":
        rows = ScanLedger(args.ledger).list_scans()
        if not args.table:
            print(json.dumps(rows, indent=2))
        else:
            scan_w = max([24, *(len(str(r["scan_key"])) for r in rows)])
            hdr = f"{'SCAN':<{scan_w}} {'BACKEND':<11} {'STATUS':<7} {'TOTAL(s)':>8} {'W(MiB/s)':>10} {'R(MiB/s)':>10}"
            print(hdr)
            print("-" * len(hdr))
            for r in rows:
                m = json.loads(r["metrics_json"]) if r.get("metrics_json") else {}
                tot_s = m.get("timings_s", {}).get("total", 0.0)
                io_tot = m.get("io", {}).get("total", {})
                print(
                    f"{r['scan_key']:<{scan_w}} {r['backend']:<11} {r['status']:<7} "
                    f"{tot_s:>8.3f} {io_tot.get('write_mib_s', 0.0):>10.1f} {io_tot.get('read_mib_s', 0.0):>10.1f}"
                )
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "bench":
        cmd_bench(args)


if __name__ == "__main__":
    main()


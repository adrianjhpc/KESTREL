"""KESTREL command-line interface."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kestrel.config import list_profiles, load_profile, profile_shell_exports
from kestrel.ingest.local import LocalIngestAdapter
from kestrel.ingest.ismrmrd import IsmrmrdIngestAdapter
from kestrel.ledger import ScanLedger
from kestrel.solvers.base import list_solvers
from kestrel.stages.stage0_prep import run_stage0_prep
from kestrel.stages.stage1_recon import run_stage1_recon
from kestrel.stages.stage2_analyze import run_stage2_analyze
from kestrel.storage import RawDaosStore, TensorStore, ZarrPosixStore, H5PosixStore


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
            with (
                _make_store(backend, scan_dir, "kspace", args.daos_pool, args.daos_cont, prefix) as k_st,
                _make_store(backend, scan_dir, "csm", args.daos_pool, args.daos_cont, prefix) as csm_st,
                _make_store(backend, scan_dir, "recon", args.daos_pool, args.daos_cont, prefix) as r_st,
            ):
                adapter.ingest_to_store(rec, k_st, axes=axes, chunk_axes=chunk_axes)
                csm_spec = run_stage0_prep(k_st, csm_st, prof) if prof.stage0.get("enabled", True) else None
                run_stage1_recon(
                    k_st, r_st, prof,
                    csm_store=csm_st if csm_spec is not None else None,
                    solver_name=solver,
                )
                metrics = run_stage2_analyze(r_st)
            ledger.upsert(rec.scan_key, prof.name, backend, solver, "done", metrics=metrics)
            print(json.dumps({"scan_key": rec.scan_key, "status": "done", "metrics": metrics}))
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

    args = p.parse_args(argv)
    if args.cmd == "profiles":
        print("\n".join(list_profiles()))
    elif args.cmd == "solvers":
        print("\n".join(list_solvers()))
    elif args.cmd == "profile-env":
        print(profile_shell_exports(load_profile(args.profile)))
    elif args.cmd == "status":
        print(json.dumps(ScanLedger(args.ledger).list_scans(), indent=2))
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()


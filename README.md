# KESTREL

**K**-space **E**ngine for **S**calable **T**ensor **R**econstruction — a DAOS-accelerated HPC imaging pipeline for general MRI reconstruction, multi-node cold I/O benchmarking, and clinical cohort ingestion.

## Overview

KESTREL provides a unified `TensorStore` abstraction for high-dimensional complex MRI k-space data—supporting both 6D 4D-Flow MRI `(venc, phase, coil, kz, ky, kx)` and 5D dynamic cardiac cine `(phase, coil, kz, ky, kx)`—across DAOS object storage and POSIX/Lustre filesystems. It is designed to eliminate POSIX metadata and page-cache bottlenecks during multi-node parallel reconstruction and distributed AI/ML patch loading.

### Key Capabilities

* **Four Interchangeable Storage Backends (`kestrel.storage`):**
  * **`raw-daos` (`RawDaosStore`):** Direct DAOS array-object tensor store with spatial tiling (`tile_spatial=64` or `32`), partial edge-tile clamping for non-divisible scanner matrices, async Event Queue (EQ) pipelining (`RAW_READ_INFLIGHT`, `RAW_CUTOUT_BATCH`, `RAW_CUTOUT_WORKERS`), batched `read_patches()` with tile deduplication, and cross-node DAOS handle broadcast (`DAOS_HANDLE_BCAST=1`).
  * **`zarr-daos` (`ZarrDaosStore`):** Zarr array interface backed by DAOS.
  * **`zarr-posix` (`ZarrPosixStore`):** Chunked Zarr store on POSIX/Lustre with configurable `KESTREL_POSIX_FSYNC=1` and automated Lustre striping.
  * **`h5-posix` (`H5PosixStore`):** Monolithic HDF5 store on POSIX/Lustre with `HDF5_USE_FILE_LOCKING=FALSE` and wide OST striping (`lfs setstripe -c -1 -S 4M`).
* **Clinical Dataset Ingestion (`kestrel.ingest`):**
  * **`IsmrmrdIngestAdapter` (`ismrmrd.py`):** Discovers and ingests real Cartesian multi-coil ISMRMRD (`.h5`) scans (e.g., OCMR cardiac cine) directly into any KESTREL backend, preserving complex phase and handling non-divisible clinical geometries.
  * Extensible adapter interface (`base.py`) with placeholders for `cmrx.py` (CMRx4DFlow2026 / CMRxRecon) and `fastmri.py`.
* **True-Cold Multi-Node Benchmarking:**
  * Slurm workflows (`slurm/run_kestrel_bench_3node.sh`, `slurm/run_kestrel_bench_multinode.sh`) with `SPLIT_READERS=1` to run write, sequential read/reconstruction, and random-patch cutouts on **separate, untouched compute nodes**, isolating true storage throughput from Linux page-cache effects.
  * Multi-node clinical cohort benchmark (`bench_ocmr_cohort.py`, `slurm/run_ocmr_cohort_bench.sh`) for heterogeneous multi-subject ingest, parallel 2D IFFT Root-Sum-of-Squares (RSS) reconstruction, and distributed `read_patches()` DataLoader epochs.
* **Telemetry, Export & Storage Maintenance:**
  * SQLite run ledger (`kestrel_state.db`) queried via `python3.12 -m kestrel.cli status --table`.
  * `export_kestrel_benchmarks.py` for generating phase/summary CSVs and multi-panel comparison charts directly from `kestrel_state.db`.
  * `cleanup_runs.py` for safely reclaiming large `kspace/` and `recon/` tensor payloads (dry-run by default) while preserving JSON, CSV, and SQLite metrics.

---

## Performance Highlights (NextGenIO)

### 9-Node True-Cold `xlarge` (56.25 GiB) Benchmark
1 writer node + 4 untouched cold sequential reader nodes + 4 untouched cold random-patch reader nodes (`SKIP_FFT=1`, POSIX backends on `/newlust` with automated Lustre striping):

| Backend (Config) | Write Wall (s) | Write (MiB/s) | Cold Seq Wall (s) | Cold Seq (MiB/s) | Cold Patch Wall (s) | Cold Patch (MiB/s) | Combined Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`raw-daos` (`tile=32`, `batch=4`)** | 9.28 | 6,207.7 | 6.11 | 9,778.3 | **8.10** | **4,739.7** | **23.50** *(1.00×)* |
| **`raw-daos` (`tile=64`)** | **8.53** | **6,756.6** | **4.69** | **12,947.6** | 10.50 | 3,611.0 | 23.71 *(1.01×)* |
| `h5-posix` (`/newlust`) | 77.82 | 740.1 | 16.57 | 3,666.7 | 14.38 | 2,660.1 | 108.78 *(4.63×)* |
| `zarr-posix` (`/newlust`) | 125.03 | 460.7 | 6.29 | 9,769.2 | 10.50 | 3,705.0 | 141.82 *(6.04×)* |
| `zarr-daos` | 133.46 | 431.6 | 6.62 | 11,740.5 | 21.66 | 1,883.5 | 161.75 *(6.88×)* |

* **End-to-end speedup:** `raw-daos` is **4.6× faster than `h5-posix`** and **6.0× faster than `zarr-posix`** on `/newlust`, and **2.0×–2.9× faster** on `large` (`14.1 GiB`) 3-node runs (with and without 3D IFFT).
* **Zero-code cold patch tuning:** Setting `tile_spatial=32` with `RAW_CUTOUT_BATCH=4` reduces spatial read amplification and boosts 4-node cold random-patch bandwidth on `raw-daos` by **+31.3%** (`3,611` → `4,740 MiB/s`).
* **Clinical bit-exact validation:** Verified against real Siemens/OCMR ISMRMRD cardiac cine scans (`(19, 15, 1, 208, 404)` and `(17, 18, 1, 208, 404)`) with **`MAX_DIFF = 0.00e+00`** across both complex k-space and 2D IFFT RSS reconstructions between `raw-daos`, `zarr-posix`, and `h5-posix`.

---

## Quick Start

### 1. Synthetic Multi-Node Benchmarks (Slurm)

```bash
# 3-node true-cold benchmark (large: 14.1 GiB, tile=32, pure I/O)
SKIP_FFT=1 RAW_CUTOUT_BATCH=4 RAW_CUTOUT_WORKERS=12 \
  sbatch slurm/run_kestrel_bench_3node.sh raw-daos large 8 32 4 128

# 9-node split true-cold benchmark (xlarge: 56.25 GiB, 1 writer + 4 seq + 4 patch)
SPLIT_READERS=1 SKIP_FFT=1 RAW_CUTOUT_BATCH=4 RAW_CUTOUT_WORKERS=12 RUN_TAG=tile32 \
  sbatch --nodes=9 slurm/run_kestrel_bench_multinode.sh raw-daos xlarge 8 32 4 128

# POSIX benchmark on high-performance Lustre (/newlust) with auto-striping and cleanup
OUT_BASE=/newlust/adrianj/kestrel_runs RUN_TAG=newlust CLEANUP_POSIX=1 SPLIT_READERS=1 SKIP_FFT=1 \
  sbatch --nodes=9 slurm/run_kestrel_bench_multinode.sh zarr-posix xlarge 8 64 4 128
```

### 2. Clinical OCMR Validation & Cohort Benchmarking

```bash
# Single-node bit-exact clinical verification (h5-posix vs. zarr-posix vs. raw-daos)
python3.12 bench_ocmr_clinical.py \
  --data-dir /newlust/adrianj/kestrel_data/ocmr \
  --out-dir /newlust/adrianj/kestrel_runs/ocmr_pilot \
  --backends h5-posix,zarr-posix,raw-daos \
  --tile-spatial 64 \
  --daos-pool tutorial --daos-cont "$DAOS_CONT"

# Multi-node true-cold clinical cohort benchmark (up to 265 OCMR scans, 9 nodes)
SPLIT_READERS=1 SKIP_FFT=0 \
  sbatch --nodes=9 slurm/run_ocmr_cohort_bench.sh raw-daos 265 8 64 64
```

### 3. Status, Export & Cleanup Utilities

```bash
# View recorded benchmark runs in kestrel_state.db
python3.12 -m kestrel.cli status --table

# Export SQLite ledger runs to CSVs and comparison charts
python3.12 export_kestrel_benchmarks.py --db kestrel_state.db --out-dir bench_exports

# Reclaim large tensor payloads from runs/ while keeping JSON/CSV metrics
python3.12 cleanup_runs.py                      # dry-run preview
python3.12 cleanup_runs.py --apply --prune-empty
```

---

## Key Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OUT_BASE` | `runs` | Base output directory for POSIX stores and run telemetry (e.g., `/newlust/adrianj/kestrel_runs`) |
| `RUN_TAG` | *(empty)* | Optional label embedded into `run_id` in `kestrel_state.db` (e.g., `newlust`, `tile32`) |
| `SKIP_FFT` | `0` | `0` runs 2D/3D IFFT RSS reconstruction during sequential reads; `1` measures pure I/O |
| `SPLIT_READERS` | `1` | Allocates separate untouched nodes for sequential read and random-patch phases |
| `RAW_READ_INFLIGHT` | `4` | Async DAOS EQ inflight depth for sequential tile reads |
| `RAW_CUTOUT_BATCH` | `4` | Async DAOS EQ batch depth for `read_patches()` cutouts |
| `RAW_CUTOUT_WORKERS` | `12` | Worker thread count for `RawDaosStore` patch assembly |
| `DAOS_HANDLE_BCAST` | `1` | Broadcasts pool/container handles from a holder process to all reader ranks |
| `LUSTRE_STRIPE` | `auto` | `auto` applies `-c -1 -S 4M` for `h5-posix` and `-c 1 -S 4M` for `zarr-posix`; set `none` or custom `lfs setstripe` args |
| `CLEANUP_POSIX` | `0` | Set to `1` to remove `kspace/` and `recon/` payloads on job exit while retaining JSON metrics |

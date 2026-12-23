#!/bin/bash
#SBATCH -D /lustre/home/nx01/nx01/adrianj/kestrel
#SBATCH -o /lustre/home/nx01/nx01/adrianj/kestrel/slurm/kestrel_2node.%A.out
#SBATCH -e /lustre/home/nx01/nx01/adrianj/kestrel/slurm/kestrel_2node.%A.err
#SBATCH -J kestrel_2node
#SBATCH --nodes=2
#SBATCH --nvram-option=1LM:1000
#SBATCH --exclude=nextgenio-cn[22-34]
#SBATCH --time=0:20:00

set -euo pipefail

# Usage:
#   sbatch slurm/run_kestrel_bench_2node.sh [backend] [preset] [read_ranks] [tile_spatial] [write_threads]
# Examples:
#   sbatch slurm/run_kestrel_bench_2node.sh raw-daos medium 8 64 4
#   sbatch slurm/run_kestrel_bench_2node.sh h5-posix medium 8 64 1
BACKEND="${1:-raw-daos}"
PRESET="${2:-medium}"
READ_RANKS="${3:-8}"
TILE_SPATIAL="${4:-64}"
WRITE_THREADS="${5:-4}"

RUN_ID="cold_${PRESET}_${SLURM_JOB_ID}"
OUT_DIR="runs/bench_2node_${SLURM_JOB_ID}"

export HFI_UNIT=1

module load gnu/11.2.0
module load python3/3.12.14

export FI_MR_CACHE_MONITOR=memhooks
export FI_MR_CACHE_MAX_COUNT=4096
export FI_MR_CACHE_MAX_SIZE=-1
export FI_OFI_RXM_SAR_LIMIT=262144

export HDF5_USE_FILE_LOCKING=FALSE
export KESTREL_POSIX_FSYNC=1
export DAOS_AGENT_DRPC_DIR=/var/run/daos_agent
export DAOS_POOL=tutorial
export DAOS_CONT="kestrel_b2_${SLURM_JOB_ID}"
export KESTREL_ZARR_DAOS_PATH="/home/nx01/nx01/adrianj/zarr-DAOS/src"
export PYTHONPATH="${KESTREL_ZARR_DAOS_PATH}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/home/software/python3/3.12.14/lib:${LD_LIBRARY_PATH:-}:/home/software/gnu/11.2/lib64"

DAOS_ARGS=()
if [[ "$BACKEND" == "zarr-daos" || "$BACKEND" == "raw-daos" ]]; then
    cleanup() {
        daos cont destroy "$DAOS_POOL" "$DAOS_CONT" --force || true
    }
    trap cleanup EXIT

    daos cont create "$DAOS_POOL" "$DAOS_CONT" --type=PYTHON
    DAOS_ARGS=(--daos-pool "$DAOS_POOL" --daos-cont "$DAOS_CONT" --daos-prefix "kestrel_${SLURM_JOB_ID}")
fi

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
NODE_W="${NODES[0]}"
NODE_R="${NODES[1]}"

echo "=== KESTREL 2-Node Cold-Read Benchmark ==="
echo "Backend=${BACKEND} | Preset=${PRESET} | Tile=${TILE_SPATIAL} | WriteThreads=${WRITE_THREADS} | ReadRanks=${READ_RANKS}"
echo "Writer=${NODE_W} -> Cold Reader=${NODE_R} | RunID=${RUN_ID}"

if [[ "$BACKEND" == "zarr-daos" || "$BACKEND" == "raw-daos" ]]; then

echo "--- Phase 1: Write on ${NODE_W} ---"
srun --nodes=1 --ntasks=1 -w "$NODE_W"     python3.12 -u -m kestrel.cli bench         --mode write         --backend "$BACKEND"         --preset "$PRESET"         --tile-spatial "$TILE_SPATIAL"         --write-threads "$WRITE_THREADS"         --run-id "$RUN_ID"         --output "$OUT_DIR"         "${DAOS_ARGS[@]}"

echo "--- Phase 2: Cold Read + Recon + Random Patches on ${NODE_R} (${READ_RANKS} ranks) ---"
srun --nodes=1 --ntasks="$READ_RANKS" -w "$NODE_R"     python3.12 -u -m kestrel.cli bench         --mode read         --backend "$BACKEND"         --preset "$PRESET"         --tile-spatial "$TILE_SPATIAL"         --patches 64         --patch-size 32         --run-id "$RUN_ID"         --output "$OUT_DIR"         "${DAOS_ARGS[@]}"

else

echo "--- Phase 1: Write on ${NODE_W} ---"
srun --nodes=1 --ntasks=1 -w "$NODE_W"     python3.12 -u -m kestrel.cli bench         --mode write         --backend "$BACKEND"         --preset "$PRESET"         --tile-spatial "$TILE_SPATIAL"         --write-threads "$WRITE_THREADS"         --run-id "$RUN_ID"         --output "$OUT_DIR"

echo "--- Phase 2: Cold Read + Recon + Random Patches on ${NODE_R} (${READ_RANKS} ranks) ---"
srun --nodes=1 --ntasks="$READ_RANKS" -w "$NODE_R"     python3.12 -u -m kestrel.cli bench         --mode read         --backend "$BACKEND"         --preset "$PRESET"         --tile-spatial "$TILE_SPATIAL"         --patches 64         --patch-size 32         --run-id "$RUN_ID"         --output "$OUT_DIR"

fi

echo "--- Aggregate Multi-Rank Cold-Read Summary ---"
python3.12 - "$OUT_DIR" "$RUN_ID" "$BACKEND" <<'PY'
import glob, json, sys
out_dir, run_id, backend = sys.argv[1:4]
files = sorted(glob.glob(f"{out_dir}/{run_id}_{backend}_read_r*.json"))
reads = [json.loads(open(f).read())["read"] for f in files]
if reads:
    tot_seq_mib = sum(r["seq_mib"] for r in reads)
    max_seq_s = max(r["seq_s"] for r in reads)
    tot_patch_mib = sum(r["patch_mib"] for r in reads)
    max_patch_s = max(r["patch_s"] for r in reads)
    print(json.dumps({
        "backend": backend,
        "run_id": run_id,
        "ranks": len(reads),
        "agg_seq_mib": round(tot_seq_mib, 2),
        "max_seq_s": round(max_seq_s, 4),
        "agg_seq_mib_s": round(tot_seq_mib / max_seq_s if max_seq_s > 0 else 0.0, 2),
        "agg_patch_mib": round(tot_patch_mib, 2),
        "max_patch_s": round(max_patch_s, 4),
        "agg_patch_mib_s": round(tot_patch_mib / max_patch_s if max_patch_s > 0 else 0.0, 2),
    }, indent=2))
PY

#!/bin/bash
#SBATCH -D /lustre/home/nx01/nx01/adrianj/kestrel
#SBATCH -o /lustre/home/nx01/nx01/adrianj/kestrel/slurm/ocmr_cohort.%A.out
#SBATCH -e /lustre/home/nx01/nx01/adrianj/kestrel/slurm/ocmr_cohort.%A.err
#SBATCH -J ocmr_cohort
#SBATCH --nodes=5
#SBATCH --nvram-option=1LM:1000
#SBATCH --exclude=nextgenio-cn[22-34]
#SBATCH --time=0:35:00

set -euo pipefail

# Usage:
#   sbatch [--nodes=5] slurm/run_ocmr_cohort_bench.sh [backend] [max_scans] [ranks_per_node] [tile_spatial] [patches_per_scan]
# Env overrides:
#   DATA_DIR=/newlust/adrianj/kestrel_data/ocmr
#   OUT_BASE=/newlust/adrianj/kestrel_runs
#   SKIP_FFT=0 (default: include real 2D IFFT RSS recon) | SKIP_FFT=1 (pure I/O)
#   SPLIT_READERS=1 (requires >=3 nodes: separate cold seq & cold patch reader nodes)
#   INGEST_WORKERS=4
#   CLEANUP_POSIX=1
BACKEND="${1:-raw-daos}"
MAX_SCANS="${2:-265}"
READ_RANKS="${3:-8}"
TILE_SPATIAL="${4:-64}"
PATCHES_PER_SCAN="${5:-64}"

DATA_DIR="${DATA_DIR:-/newlust/adrianj/kestrel_data/ocmr}"
OUT_BASE="${OUT_BASE:-/newlust/adrianj/kestrel_runs}"
SKIP_FFT="${SKIP_FFT:-0}"
SPLIT_READERS="${SPLIT_READERS:-1}"
INGEST_WORKERS="${INGEST_WORKERS:-4}"
PATCH_SIZE="${PATCH_SIZE:-32}"
DAOS_HANDLE_BCAST="${DAOS_HANDLE_BCAST:-1}"
LUSTRE_STRIPE="${LUSTRE_STRIPE:-auto}"
CLEANUP_POSIX="${CLEANUP_POSIX:-1}"

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
TOTAL_NODES="${#NODES[@]}"
if (( TOTAL_NODES < 3 )); then
    echo "ERROR: Need at least 3 nodes (1 ingest + >=2 readers), got ${TOTAL_NODES}." >&2
    exit 1
fi

NODE_W="${NODES[0]}"
if [[ "$SPLIT_READERS" == "1" ]]; then
    HALF=$(( (TOTAL_NODES - 1) / 2 ))
    SEQ_NODES=("${NODES[@]:1:$HALF}")
    PATCH_NODES=("${NODES[@]:$((1 + HALF))}")
else
    SEQ_NODES=("${NODES[@]:1}")
    PATCH_NODES=("${NODES[@]:1}")
fi

N_SEQ_NODES="${#SEQ_NODES[@]}"
N_PATCH_NODES="${#PATCH_NODES[@]}"
SEQ_NODELIST="$(IFS=,; echo "${SEQ_NODES[*]}")"
PATCH_NODELIST="$(IFS=,; echo "${PATCH_NODES[*]}")"

RUN_ID="ocmr_${BACKEND}_${MAX_SCANS}s_${SLURM_JOB_ID}"
OUT_DIR="${OUT_BASE}/ocmr_cohort_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

export HFI_UNIT=1
module load gnu/11.2.0
module load python3/3.12.14

export FI_MR_CACHE_MONITOR=memhooks
export FI_MR_CACHE_MAX_COUNT=4096
export FI_MR_CACHE_MAX_SIZE=-1
export FI_OFI_RXM_SAR_LIMIT=262144
export RAW_READ_INFLIGHT="${RAW_READ_INFLIGHT:-4}"
export RAW_CUTOUT_BATCH="${RAW_CUTOUT_BATCH:-4}"
export HDF5_USE_FILE_LOCKING=FALSE
export KESTREL_POSIX_FSYNC=1
export DAOS_AGENT_DRPC_DIR=/var/run/daos_agent
export DAOS_POOL=tutorial
export DAOS_CONT="kestrel_ocmr_${SLURM_JOB_ID}"
export KESTREL_ZARR_DAOS_PATH="/home/nx01/nx01/adrianj/zarr-DAOS/src"
export PYTHONPATH="${KESTREL_ZARR_DAOS_PATH}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/home/software/python3/3.12.14/lib:${LD_LIBRARY_PATH:-}:/home/software/gnu/11.2/lib64"

DAOS_ARGS=()
HOLDER_PID=""
HANDLE_FILE=""
if [[ "$BACKEND" == "zarr-daos" || "$BACKEND" == "raw-daos" ]]; then
    cleanup_daos() {
        [[ -n "$HOLDER_PID" ]] && kill -TERM "$HOLDER_PID" 2>/dev/null || true
        [[ -n "$HOLDER_PID" ]] && wait "$HOLDER_PID" 2>/dev/null || true
        [[ -n "$HANDLE_FILE" ]] && rm -f "$HANDLE_FILE" || true
        daos cont destroy "$DAOS_POOL" "$DAOS_CONT" --force || true
    }
    trap cleanup_daos EXIT
    daos cont create "$DAOS_POOL" "$DAOS_CONT" --type=PYTHON
    DAOS_ARGS=(--daos-pool "$DAOS_POOL" --daos-cont "$DAOS_CONT" --daos-prefix "ocmr_${SLURM_JOB_ID}")

    if [[ "$DAOS_HANDLE_BCAST" == "1" ]]; then
        HANDLE_FILE="${OUT_DIR}/${RUN_ID}_daos_handles.json"
        python3.12 -u -m kestrel.cli bench \
            --mode daos-handle-serve \
            --backend "$BACKEND" \
            --run-id "$RUN_ID" \
            --output "$OUT_DIR" \
            --handle-file "$HANDLE_FILE" \
            --daos-pool "$DAOS_POOL" \
            --daos-cont "$DAOS_CONT" &
        HOLDER_PID=$!
        for _ in $(seq 1 300); do
            [[ -f "$HANDLE_FILE" ]] && break
            sleep 0.1
        done
        export KESTREL_DAOS_HANDLE_FILE="$HANDLE_FILE"
    fi
else
    if [[ "$LUSTRE_STRIPE" != "none" ]] && command -v lfs >/dev/null 2>&1; then
        lfs setstripe -c 1 -S 4M "$OUT_DIR" 2>/dev/null || true
    fi
    if [[ "$CLEANUP_POSIX" == "1" ]]; then
        trap 'rm -rf "${OUT_DIR}/cohort" || true' EXIT
    fi
fi

FFT_ARGS=()
[[ "$SKIP_FFT" == "1" ]] && FFT_ARGS=(--skip-fft)

# raw-daos uses 1 proc/node (threaded EQ); POSIX & zarr-daos use READ_RANKS procs/node
if [[ "$BACKEND" == "raw-daos" ]]; then
    NTASKS_PER_NODE=1
else
    NTASKS_PER_NODE="$READ_RANKS"
fi
SEQ_NTASKS=$((N_SEQ_NODES * NTASKS_PER_NODE))
PATCH_NTASKS=$((N_PATCH_NODES * NTASKS_PER_NODE))

echo "=== KESTREL Clinical OCMR Cohort Benchmark ==="
echo "Backend=${BACKEND} | MaxScans=${MAX_SCANS} | Tile=${TILE_SPATIAL} | SkipFFT=${SKIP_FFT} | SplitReaders=${SPLIT_READERS}"
echo "Ingest=${NODE_W} -> ColdSeq(${N_SEQ_NODES})=${SEQ_NODELIST} -> ColdPatch(${N_PATCH_NODES})=${PATCH_NODELIST}"

echo "--- Phase 1: Ingest OCMR Cohort on ${NODE_W} ---"
srun --nodes=1 --ntasks=1 --ntasks-per-node=1 -w "$NODE_W" \
    python3.12 -u bench_ocmr_cohort.py \
        --mode ingest \
        --backend "$BACKEND" \
        --run-id "$RUN_ID" \
        --output "$OUT_DIR" \
        --data-dir "$DATA_DIR" \
        --max-scans "$MAX_SCANS" \
        --tile-spatial "$TILE_SPATIAL" \
        --ingest-workers "$INGEST_WORKERS" \
        ${DAOS_ARGS[@]+"${DAOS_ARGS[@]}"}

echo "--- Phase 2: Cold Sequential Read + Recon across ${N_SEQ_NODES} nodes (${SEQ_NTASKS} tasks) ---"
srun --nodes="$N_SEQ_NODES" --ntasks="$SEQ_NTASKS" --ntasks-per-node="$NTASKS_PER_NODE" -w "$SEQ_NODELIST" \
    python3.12 -u bench_ocmr_cohort.py \
        --mode read --tag seq \
        --backend "$BACKEND" \
        --run-id "$RUN_ID" \
        --output "$OUT_DIR" \
        ${FFT_ARGS[@]+"${FFT_ARGS[@]}"} \
        ${DAOS_ARGS[@]+"${DAOS_ARGS[@]}"}

python3.12 -u bench_ocmr_cohort.py --mode agg --tag seq --backend "$BACKEND" --run-id "$RUN_ID" --output "$OUT_DIR"

echo "--- Phase 3: Cold Batched Random-Patch DataLoader across ${N_PATCH_NODES} nodes (${PATCH_NTASKS} tasks) ---"
srun --nodes="$N_PATCH_NODES" --ntasks="$PATCH_NTASKS" --ntasks-per-node="$NTASKS_PER_NODE" -w "$PATCH_NODELIST" \
    python3.12 -u bench_ocmr_cohort.py \
        --mode read --tag patch \
        --backend "$BACKEND" \
        --run-id "$RUN_ID" \
        --output "$OUT_DIR" \
        --patches-per-scan "$PATCHES_PER_SCAN" \
        --patch-size "$PATCH_SIZE" \
        ${DAOS_ARGS[@]+"${DAOS_ARGS[@]}"}

python3.12 -u bench_ocmr_cohort.py --mode agg --tag patch --backend "$BACKEND" --run-id "$RUN_ID" --output "$OUT_DIR"

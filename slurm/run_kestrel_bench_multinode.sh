#!/bin/bash
#SBATCH -D /lustre/home/nx01/nx01/adrianj/kestrel
#SBATCH -o /lustre/home/nx01/nx01/adrianj/kestrel/slurm/kestrel_multi.%A.out
#SBATCH -e /lustre/home/nx01/nx01/adrianj/kestrel/slurm/kestrel_multi.%A.err
#SBATCH -J kestrel_multi
#SBATCH --nodes=5
#SBATCH --nvram-option=1LM:1000
#SBATCH --exclude=nextgenio-cn[22-34]
#SBATCH --time=0:35:00

set -euo pipefail

# Multi-node reader scaling benchmark (1 writer node + N concurrent reader nodes).
#
# Usage:
#   sbatch [--nodes=5] slurm/run_kestrel_bench_multinode.sh [backend] [preset] [ranks_per_node] [tile_spatial] [write_threads] [patches_per_rank]
#
# Env overrides:
#   SKIP_FFT=1 (default: pure I/O scaling) | SKIP_FFT=0 (include 3D IFFT compute in Phase 2)
#   PATCH_SIZE=32 (default spatial patch edge length)
#   READ_MODE=auto (default: 1 proc x N threads per node for raw-daos; N procs/node for zarr-daos & POSIX)
#   SEQ_BATCH=0 (default: zero-barrier streaming for raw-daos, 1 otherwise)
#   DAOS_HANDLE_BCAST=1 (default: broadcast DAOS pool/cont handles across all reader nodes)
#   SPLIT_READERS=0 (default: all non-writer nodes run Phase 2 then Phase 3)
#                 1 (requires >=3 nodes: split non-writer nodes 50/50 so Phase 3 nodes are 100% cold)
#
# Examples:
#   # 1 writer + 4 concurrent reader nodes on xlarge (56.25 GiB)
#   sbatch --nodes=5 slurm/run_kestrel_bench_multinode.sh raw-daos xlarge 8 64 4 128
#   # 1 writer + 4 cold seq reader nodes + 4 separate cold patch reader nodes
#   SPLIT_READERS=1 sbatch --nodes=9 slurm/run_kestrel_bench_multinode.sh raw-daos xlarge 8 64 4 128
BACKEND="${1:-raw-daos}"
PRESET="${2:-xlarge}"
READ_RANKS="${3:-8}"
TILE_SPATIAL="${4:-64}"
WRITE_THREADS="${5:-4}"
PATCHES="${6:-128}"
PATCH_SIZE="${PATCH_SIZE:-32}"
SKIP_FFT="${SKIP_FFT:-1}"
READ_MODE="${READ_MODE:-auto}"
SEQ_BATCH="${SEQ_BATCH:-0}"
DAOS_HANDLE_BCAST="${DAOS_HANDLE_BCAST:-1}"
SPLIT_READERS="${SPLIT_READERS:-0}"

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
TOTAL_NODES="${#NODES[@]}"
if (( TOTAL_NODES < 2 )); then
    echo "ERROR: Need at least 2 nodes (1 writer + >=1 reader), got ${TOTAL_NODES}." >&2
    exit 1
fi

NODE_W="${NODES[0]}"
if [[ "$SPLIT_READERS" == "1" ]]; then
    if (( TOTAL_NODES < 3 )); then
        echo "ERROR: SPLIT_READERS=1 requires at least 3 nodes, got ${TOTAL_NODES}." >&2
        exit 1
    fi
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

OUT_BASE="${OUT_BASE:-runs}"
RUN_TAG="${RUN_TAG:-}"
LUSTRE_STRIPE="${LUSTRE_STRIPE:-auto}"
CLEANUP_POSIX="${CLEANUP_POSIX:-0}"

TAG_PART="${RUN_TAG:+${RUN_TAG}_}"
RUN_ID="multi${N_SEQ_NODES}r_${TAG_PART}${PRESET}_${SLURM_JOB_ID}"
OUT_DIR="${OUT_BASE}/bench_multi_${SLURM_JOB_ID}"

export HFI_UNIT=1

module load gnu/11.2.0
module load python3/3.12.14

export FI_MR_CACHE_MONITOR=memhooks
export FI_MR_CACHE_MAX_COUNT=4096
export FI_MR_CACHE_MAX_SIZE=-1
export FI_OFI_RXM_SAR_LIMIT=262144

export RAW_WRITE_WORKERS="${RAW_WRITE_WORKERS:-$WRITE_THREADS}"
export RAW_READ_WORKERS="${RAW_READ_WORKERS:-$READ_RANKS}"
export RAW_READ_INFLIGHT="${RAW_READ_INFLIGHT:-4}"
export RAW_CUTOUT_WORKERS="${RAW_CUTOUT_WORKERS:-$READ_RANKS}"
export RAW_CUTOUT_BATCH="${RAW_CUTOUT_BATCH:-8}"
export RAW_OUT_POOL_MB="${RAW_OUT_POOL_MB:-6144}"

export HDF5_USE_FILE_LOCKING=FALSE
export KESTREL_POSIX_FSYNC=1
export DAOS_AGENT_DRPC_DIR=/var/run/daos_agent
export DAOS_POOL=tutorial
export DAOS_CONT="kestrel_m_${SLURM_JOB_ID}"
export KESTREL_ZARR_DAOS_PATH="/home/nx01/nx01/adrianj/zarr-DAOS/src"
export PYTHONPATH="${KESTREL_ZARR_DAOS_PATH}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/home/software/python3/3.12.14/lib:${LD_LIBRARY_PATH:-}:/home/software/gnu/11.2/lib64"

DAOS_ARGS=()
HOLDER_PID=""
HANDLE_FILE=""
if [[ "$BACKEND" == "zarr-daos" || "$BACKEND" == "raw-daos" ]]; then
    cleanup() {
        if [[ -n "$HOLDER_PID" ]]; then
            kill -TERM "$HOLDER_PID" 2>/dev/null || true
            wait "$HOLDER_PID" 2>/dev/null || true
        fi
        if [[ -n "$HANDLE_FILE" ]]; then
            rm -f "$HANDLE_FILE" || true
        fi
        daos cont destroy "$DAOS_POOL" "$DAOS_CONT" --force || true
    }
    trap cleanup EXIT

    daos cont create "$DAOS_POOL" "$DAOS_CONT" --type=PYTHON
    DAOS_ARGS=(--daos-pool "$DAOS_POOL" --daos-cont "$DAOS_CONT" --daos-prefix "kestrel_${SLURM_JOB_ID}")

    if [[ "$DAOS_HANDLE_BCAST" == "1" ]]; then
        mkdir -p "$OUT_DIR"
        HANDLE_FILE="${OUT_DIR}/${RUN_ID}_daos_handles.json"
        rm -f "$HANDLE_FILE"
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
            if [[ -f "$HANDLE_FILE" ]]; then
                break
            fi
            if ! kill -0 "$HOLDER_PID" 2>/dev/null; then
                echo "ERROR: DAOS handle holder exited before publishing $HANDLE_FILE" >&2
                exit 1
            fi
            sleep 0.1
        done
        if [[ ! -f "$HANDLE_FILE" ]]; then
            echo "ERROR: Timed out waiting for DAOS handle file $HANDLE_FILE" >&2
            exit 1
        fi
        export KESTREL_DAOS_HANDLE_FILE="$HANDLE_FILE"
    fi
fi

if [[ "$BACKEND" == "zarr-posix" || "$BACKEND" == "h5-posix" ]]; then
    mkdir -p "$OUT_DIR"
    if [[ "$LUSTRE_STRIPE" != "none" ]] && command -v lfs >/dev/null 2>&1; then
        if [[ "$LUSTRE_STRIPE" == "auto" ]]; then
            if [[ "$BACKEND" == "h5-posix" ]]; then
                lfs setstripe -c -1 -S 4M "$OUT_DIR" 2>/dev/null || true
            else
                lfs setstripe -c 1 -S 4M "$OUT_DIR" 2>/dev/null || true
            fi
        else
            # shellcheck disable=SC2086
            lfs setstripe $LUSTRE_STRIPE "$OUT_DIR" 2>/dev/null || true
        fi
    fi
    if [[ "$CLEANUP_POSIX" == "1" ]]; then
        cleanup_posix() {
            rm -rf "${OUT_DIR}/${RUN_ID}/kspace" "${OUT_DIR}/${RUN_ID}/recon" || true
        }
        trap cleanup_posix EXIT
    fi
fi

FFT_ARGS=()
if [[ "$SKIP_FFT" == "1" ]]; then
    FFT_ARGS=(--skip-fft)
fi

if [[ "$READ_MODE" == "auto" ]]; then
    if [[ "$BACKEND" == "raw-daos" ]]; then
        EFF_READ_MODE="threads"
    else
        EFF_READ_MODE="procs"
    fi
else
    EFF_READ_MODE="$READ_MODE"
fi

if [[ "$EFF_READ_MODE" == "threads" && "$BACKEND" != "h5-posix" ]]; then
    READ_NTASKS_PER_NODE=1
    READ_THREADS="$READ_RANKS"
    PATCHES_PER_TASK=$((PATCHES * READ_RANKS))
else
    READ_NTASKS_PER_NODE="$READ_RANKS"
    READ_THREADS=1
    PATCHES_PER_TASK="$PATCHES"
fi

SEQ_TOTAL_NTASKS=$((N_SEQ_NODES * READ_NTASKS_PER_NODE))
PATCH_TOTAL_NTASKS=$((N_PATCH_NODES * READ_NTASKS_PER_NODE))

echo "=== KESTREL Multi-Node Reader Scaling Benchmark ==="
echo "Backend=${BACKEND} | Preset=${PRESET} | Tile=${TILE_SPATIAL} | WriteThreads=${WRITE_THREADS} | ReadMode=${EFF_READ_MODE} (${READ_NTASKS_PER_NODE}x${READ_THREADS}/node) | Patches=${PATCHES_PER_TASK}x${PATCH_SIZE}/task | SkipFFT=${SKIP_FFT} | HandleBcast=${DAOS_HANDLE_BCAST} | SplitReaders=${SPLIT_READERS}"
echo "Writer=${NODE_W} -> SeqReaders(${N_SEQ_NODES})=${SEQ_NODELIST} -> PatchReaders(${N_PATCH_NODES})=${PATCH_NODELIST} | RunID=${RUN_ID}"
echo "OutDir=${OUT_DIR} | LustreStripe=${LUSTRE_STRIPE} | CleanupPosix=${CLEANUP_POSIX}"

echo "--- Phase 1: Write on ${NODE_W} ---"
srun --nodes=1 --ntasks=1 --ntasks-per-node=1 -w "$NODE_W" \
    python3.12 -u -m kestrel.cli bench \
        --mode write \
        --backend "$BACKEND" \
        --preset "$PRESET" \
        --tile-spatial "$TILE_SPATIAL" \
        --write-threads "$WRITE_THREADS" \
        --run-id "$RUN_ID" \
        --output "$OUT_DIR" \
        ${DAOS_ARGS[@]+"${DAOS_ARGS[@]}"}

echo "--- Phase 2: Cold Sequential Read across ${N_SEQ_NODES} nodes (${SEQ_TOTAL_NTASKS} procs x ${READ_THREADS} threads) ---"
srun --nodes="$N_SEQ_NODES" --ntasks="$SEQ_TOTAL_NTASKS" --ntasks-per-node="$READ_NTASKS_PER_NODE" -w "$SEQ_NODELIST" \
    python3.12 -u -m kestrel.cli bench \
        --mode read \
        --tag seq \
        --backend "$BACKEND" \
        --preset "$PRESET" \
        --tile-spatial "$TILE_SPATIAL" \
        --read-threads "$READ_THREADS" \
        --seq-batch "$SEQ_BATCH" \
        --patches 0 \
        ${FFT_ARGS[@]+"${FFT_ARGS[@]}"} \
        --run-id "$RUN_ID" \
        --output "$OUT_DIR" \
        ${DAOS_ARGS[@]+"${DAOS_ARGS[@]}"}

echo "--- Phase 2 Aggregate (Multi-Node Seq) ---"
python3.12 -u -m kestrel.cli bench \
    --mode agg \
    --tag seq \
    --backend "$BACKEND" \
    --preset "$PRESET" \
    --run-id "$RUN_ID" \
    --output "$OUT_DIR"

echo "--- Phase 3: Random-Patch Read across ${N_PATCH_NODES} nodes (${PATCH_TOTAL_NTASKS} procs x ${READ_THREADS} threads, --skip-seq) ---"
srun --nodes="$N_PATCH_NODES" --ntasks="$PATCH_TOTAL_NTASKS" --ntasks-per-node="$READ_NTASKS_PER_NODE" -w "$PATCH_NODELIST" \
    python3.12 -u -m kestrel.cli bench \
        --mode read \
        --tag patch \
        --skip-seq \
        --backend "$BACKEND" \
        --preset "$PRESET" \
        --tile-spatial "$TILE_SPATIAL" \
        --read-threads "$READ_THREADS" \
        --patches "$PATCHES_PER_TASK" \
        --patch-size "$PATCH_SIZE" \
        --run-id "$RUN_ID" \
        --output "$OUT_DIR" \
        ${DAOS_ARGS[@]+"${DAOS_ARGS[@]}"}

echo "--- Phase 3 Aggregate (Multi-Node Patch) ---"
python3.12 -u -m kestrel.cli bench \
    --mode agg \
    --tag patch \
    --backend "$BACKEND" \
    --preset "$PRESET" \
    --run-id "$RUN_ID" \
    --output "$OUT_DIR"

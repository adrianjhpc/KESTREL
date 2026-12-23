#!/bin/bash
#SBATCH -D /lustre/home/nx01/nx01/adrianj/kestrel
#SBATCH -o /lustre/home/nx01/nx01/adrianj/kestrel/slurm/kestrel_3node.%A.out
#SBATCH -e /lustre/home/nx01/nx01/adrianj/kestrel/slurm/kestrel_3node.%A.err
#SBATCH -J kestrel_3node
#SBATCH --nodes=3
#SBATCH --nvram-option=1LM:1000
#SBATCH --exclude=nextgenio-cn[22-34]
#SBATCH --time=0:25:00

set -euo pipefail

# Usage:
#   sbatch slurm/run_kestrel_bench_3node.sh [backend] [preset] [read_ranks] [tile_spatial] [write_threads] [patches]
# Env overrides:
#   SKIP_FFT=1 (default: pure I/O ceiling) | SKIP_FFT=0 (include FFT compute in Phase 2)
#   PATCH_SIZE=32 (default spatial patch edge length)
#   READ_MODE=auto (default: 1 proc batched sliding-EQ for raw-daos; N procs for zarr-daos & POSIX) | threads | procs
#   SEQ_BATCH=0 (default: continuous zero-barrier streaming for raw-daos, 1 otherwise)
#   DAOS_HANDLE_BCAST=1 (default: broadcast DAOS pool/cont handles via local2global/global2local)
# Examples:
#   sbatch slurm/run_kestrel_bench_3node.sh raw-daos large 8 64 4 128
#   SKIP_FFT=0 sbatch slurm/run_kestrel_bench_3node.sh raw-daos medium 8 64 4 64
BACKEND="${1:-raw-daos}"
PRESET="${2:-large}"
READ_RANKS="${3:-8}"
TILE_SPATIAL="${4:-64}"
WRITE_THREADS="${5:-4}"
PATCHES="${6:-128}"
PATCH_SIZE="${PATCH_SIZE:-32}"
SKIP_FFT="${SKIP_FFT:-1}"
READ_MODE="${READ_MODE:-auto}"
SEQ_BATCH="${SEQ_BATCH:-0}"
DAOS_HANDLE_BCAST="${DAOS_HANDLE_BCAST:-1}"

OUT_BASE="${OUT_BASE:-runs}"
RUN_TAG="${RUN_TAG:-}"
LUSTRE_STRIPE="${LUSTRE_STRIPE:-auto}"
CLEANUP_POSIX="${CLEANUP_POSIX:-0}"

TAG_PART="${RUN_TAG:+${RUN_TAG}_}"
RUN_ID="cold3_${TAG_PART}${PRESET}_${SLURM_JOB_ID}"
OUT_DIR="${OUT_BASE}/bench_3node_${SLURM_JOB_ID}"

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

export HDF5_USE_FILE_LOCKING=FALSE
export KESTREL_POSIX_FSYNC=1
export DAOS_AGENT_DRPC_DIR=/var/run/daos_agent
export DAOS_POOL=tutorial
export DAOS_CONT="kestrel_b3_${SLURM_JOB_ID}"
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

# In auto mode:
#   - raw-daos uses 1 process/node with batched sliding-window async EQ (zero nested thread pools,
#     full cross-batch tile deduplication on random patches).
#   - zarr-daos & POSIX use N processes/node (avoids Zarr-Python 3 single-loop/GIL bottleneck and h5py locks).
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
    READ_NTASKS=1
    READ_THREADS="$READ_RANKS"
    PATCHES_PER_TASK=$((PATCHES * READ_RANKS))
else
    READ_NTASKS="$READ_RANKS"
    READ_THREADS=1
    PATCHES_PER_TASK="$PATCHES"
fi

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
NODE_W="${NODES[0]}"
NODE_R1="${NODES[1]}"
NODE_R2="${NODES[2]}"

echo "=== KESTREL 3-Node True Cold-Read Benchmark ==="
echo "Backend=${BACKEND} | Preset=${PRESET} | Tile=${TILE_SPATIAL} | WriteThreads=${WRITE_THREADS} | ReadMode=${EFF_READ_MODE} (${READ_NTASKS}x${READ_THREADS}) | Patches=${PATCHES_PER_TASK}x${PATCH_SIZE}/task | SkipFFT=${SKIP_FFT} | HandleBcast=${DAOS_HANDLE_BCAST}"
echo "Writer=${NODE_W} -> Cold Seq=${NODE_R1} -> Cold Patch=${NODE_R2} | RunID=${RUN_ID}"
echo "OutDir=${OUT_DIR} | LustreStripe=${LUSTRE_STRIPE} | CleanupPosix=${CLEANUP_POSIX}"

echo "--- Phase 1: Write on ${NODE_W} ---"
srun --nodes=1 --ntasks=1 -w "$NODE_W" \
    python3.12 -u -m kestrel.cli bench \
        --mode write \
        --backend "$BACKEND" \
        --preset "$PRESET" \
        --tile-spatial "$TILE_SPATIAL" \
        --write-threads "$WRITE_THREADS" \
        --run-id "$RUN_ID" \
        --output "$OUT_DIR" \
        ${DAOS_ARGS[@]+"${DAOS_ARGS[@]}"}

echo "--- Phase 2: Cold Sequential Read on ${NODE_R1} (${READ_NTASKS} proc x ${READ_THREADS} threads, patches=0) ---"
srun --nodes=1 --ntasks="$READ_NTASKS" -w "$NODE_R1" \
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

echo "--- Phase 2 Aggregate (Cold Seq) ---"
python3.12 -u -m kestrel.cli bench \
    --mode agg \
    --tag seq \
    --backend "$BACKEND" \
    --preset "$PRESET" \
    --run-id "$RUN_ID" \
    --output "$OUT_DIR"

echo "--- Phase 3: Truly Cold Random-Patch Read on ${NODE_R2} (${READ_NTASKS} proc x ${READ_THREADS} threads, --skip-seq) ---"
srun --nodes=1 --ntasks="$READ_NTASKS" -w "$NODE_R2" \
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

echo "--- Phase 3 Aggregate (Cold Patch) ---"
python3.12 -u -m kestrel.cli bench \
    --mode agg \
    --tag patch \
    --backend "$BACKEND" \
    --preset "$PRESET" \
    --run-id "$RUN_ID" \
    --output "$OUT_DIR"

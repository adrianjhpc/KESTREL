#!/bin/bash
#SBATCH -D /lustre/home/nx01/nx01/adrianj/kestrel
#SBATCH -o /lustre/home/nx01/nx01/adrianj/kestrel/slurm/kestrel.%A.out
#SBATCH -e /lustre/home/nx01/nx01/adrianj/kestrel/slurm/kestrel.%A.err
#SBATCH -J kestrel_daos
#SBATCH --nodes=1
#SBATCH --nvram-option=1LM:1000
#SBATCH --exclude=nextgenio-cn[22-34]
#SBATCH --time=0:10:00

set -euo pipefail

BACKEND="${1:-zarr-daos}"
PROFILE="${2:-cartesian_3d}"
INPUT_DIR="${3:-data/ocmr}"
SOLVER="${4:-rss_ifft}"
OUTPUT_DIR="runs/ocmr_${BACKEND}_${SLURM_JOB_ID}"

export HFI_UNIT=1

module load gnu/11.2.0
module load python3/3.12.14

export FI_MR_CACHE_MONITOR=memhooks
export FI_MR_CACHE_MAX_COUNT=4096
export FI_MR_CACHE_MAX_SIZE=-1
export FI_OFI_RXM_SAR_LIMIT=262144

export DAOS_AGENT_DRPC_DIR=/var/run/daos_agent
export DAOS_POOL=tutorial
export DAOS_CONT="kestrel_${SLURM_JOB_ID}"
export KESTREL_ZARR_DAOS_PATH="/home/nx01/nx01/adrianj/zarr-DAOS/src"
export PYTHONPATH="${KESTREL_ZARR_DAOS_PATH}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/home/software/python3/3.12.14/lib:${LD_LIBRARY_PATH:-}:/home/software/gnu/11.2/lib64"

export HDF5_USE_FILE_LOCKING=FALSE

DAOS_ARGS=()
if [[ "$BACKEND" == "zarr-daos" || "$BACKEND" == "raw-daos" ]]; then
    cleanup() {
        daos cont destroy "$DAOS_POOL" "$DAOS_CONT" --force || true
    }
    trap cleanup EXIT

    daos cont create "$DAOS_POOL" "$DAOS_CONT" --type=PYTHON
    DAOS_ARGS=(--daos-pool "$DAOS_POOL" --daos-cont "$DAOS_CONT" --daos-prefix "kestrel_${SLURM_JOB_ID}")
fi

echo "Running kestrel on $(hostname) | backend=${BACKEND} | profile=${PROFILE} | solver=${SOLVER}"

if [[ "$BACKEND" == "zarr-daos" || "$BACKEND" == "raw-daos" ]]; then
srun --nodes=1 --ntasks=1 \
    python3.12 -u -m kestrel.cli run \
        --profile "$PROFILE" \
        --input "$INPUT_DIR" \
        --output "$OUTPUT_DIR" \
        --backend "$BACKEND" \
        --solver "$SOLVER" \
        "${DAOS_ARGS[@]}"
else
srun --nodes=1 --ntasks=1 \
    python3.12 -u -m kestrel.cli run \
        --profile "$PROFILE" \
        --input "$INPUT_DIR" \
        --output "$OUTPUT_DIR" \
        --backend "$BACKEND" \
        --solver "$SOLVER" 
fi



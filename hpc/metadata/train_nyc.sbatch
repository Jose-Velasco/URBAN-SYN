#!/bin/bash
#SBATCH --job-name=diffrntraj_metadata
#SBATCH --partition=gpuqm
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Submit from URBAN-SYN: mkdir -p logs && sbatch hpc/metadata/train_nyc.sbatch
# Override partition/GPU with sbatch options; Python options follow the script.
set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$PROJECT_ROOT"
[[ -f src/urban_syn/diffusion/conditional/run_baseline.py ]] || {
    echo "Submit from the URBAN-SYN root (or set PROJECT_ROOT)." >&2; exit 1;
}
IMAGE=${IMAGE:-$PROJECT_ROOT/hpc/metadata/metadata.sif}
[[ -f "$IMAGE" ]] || { echo "Missing container image: $IMAGE" >&2; exit 1; }
CONTAINER_RUNNER=$(command -v apptainer || command -v singularity) || {
    echo "Load an Apptainer/Singularity module first (module avail)." >&2; exit 1;
}
RUN_DIR=${RUN_DIR:-outputs/metadata/job-${SLURM_JOB_ID:-local}}
FMM_MODE=${FMM_MODE:-convert}
EXTRA=()
if [[ ${GENERATE_ONLY:-0} == 1 ]]; then
    EXTRA+=(--generate-only)
fi
nvidia-smi
echo "Node $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
"$CONTAINER_RUNNER" exec --nv \
    --bind "$PROJECT_ROOT:/workspace/URBAN-SYN" \
    --pwd /workspace/URBAN-SYN \
    --env PYTHONPATH=/workspace/URBAN-SYN/src \
    --env PYTHONUNBUFFERED=1 \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --env MPLCONFIGDIR=/tmp/metadata-matplotlib \
    --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" \
    "$IMAGE" python -B -m urban_syn.diffusion.conditional.run_baseline \
    --output "$RUN_DIR" --fmm-mode "$FMM_MODE" --device cuda \
    "${EXTRA[@]}" "$@"

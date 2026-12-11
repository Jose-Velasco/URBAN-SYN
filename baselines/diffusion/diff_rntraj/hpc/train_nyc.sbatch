#!/bin/bash
#SBATCH --job-name=diffrntraj_nyc_h100
#SBATCH --partition=gpuqm
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Train Diff-RNTraj on NYC inside the Apptainer image, then generate trajectories with the trained model 
# Submit from the diff_rntraj folder on the HPC, e.g.
#   cd ~/URBAN-SYN/baselines/diffusion/diff_rntraj && mkdir -p logs && sbatch hpc/train_nyc.sbatch

# Trains for 1000 epochs. Extra arguments go to both multi_main.py and generate_data.py (they take
# the same options) after --epochs 1000, so they override it, e.g.   sbatch hpc/train_nyc.sbatch --epochs 5

# Outputs: repo/results/NYC/ (model, losses, run_times.txt) and repo/generate_data/NYC/ (trajectories).
# Generation only, with the model already in repo/results/NYC/:
#   sbatch --export=ALL,GENERATE_ONLY=1 hpc/train_nyc.sbatch
# If repo/data/NYC/graph/road_embed.txt is missing (pipeline run locally only up to the graph
# step, e.g. on a computer without an NVIDIA GPU), the job trains the road embedding first.
#
# Connectivity experiment change: spatial validity loss (L3, see the README). SPATIAL_LOSS picks the version.
#   original  (default) the authors' L3: a count with no gradient, so the model never learns from it (every
#             run so far). Outputs in repo/results/NYC/ and repo/generate_data/NYC/, as above.
#   soft      L3 with a gradient. Outputs in repo/results/NYC_soft/ and repo/generate_data/NYC_soft/.
#   sbatch --export=ALL,SPATIAL_LOSS=soft hpc/train_nyc.sbatch
# RUN_NAME replaces the folder name (e.g. to keep an existing model:  --export=ALL,RUN_NAME=NYC_original_2);
# the soft L3's settings go in as extra arguments, e.g.  sbatch --export=ALL,SPATIAL_LOSS=soft hpc/train_nyc.sbatch --spatial_weight 0.1

set -eo pipefail
# Paths below (repo/, diffrntraj.sif, logs/) are relative to the folder the job was submitted from.
cd "${SLURM_SUBMIT_DIR:-$HOME/URBAN-SYN/baselines/diffusion/diff_rntraj}"
[ -f diffrntraj.sif ] || { echo "diffrntraj.sif not found in $PWD - submit from the diff_rntraj folder"; exit 1; }

# Apptainer (/usr/bin/apptainer on the CoE HPC); Singularity as a fallback.
RUN=$(command -v apptainer || command -v singularity)
now() { date '+%Y-%m-%d %H:%M:%S'; }

[ -d repo/data/NYC/gen_train ] || { echo "repo/data/NYC/gen_train is missing - rerun the convert step locally and upload repo/data/NYC"; exit 1; }
[ -f repo/data/NYC/graph/graph_edge.edgelist ] || { echo "repo/data/NYC/graph/graph_edge.edgelist is missing - run the pipeline locally up to the graph step and upload repo/data/NYC"; exit 1; }

nvidia-smi

echo "Node $(hostname), assigned GPU index: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
# awk reads all lines (head -1 would kill nvidia-smi with SIGPIPE on multi-GPU nodes,
# and pipefail would then stop the job); || true so this line can never fail the job.
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'NR==1' || true)

# --nv exposes the GPU; the repo (code + data/NYC) is mounted, results are written back into it.
container() {
    # PYTHONUNBUFFERED=1: Python output shows up in the .out log right away, not in delayed chunks.
    "$RUN" exec --nv --env PYTHONUNBUFFERED=1 --bind "$PWD/repo:/workspace/repo" --pwd /workspace/repo diffrntraj.sif "$@"
}

# Quick GPU test before anything else: a broken GPU (e.g. cs002 GPU 0, "CUDA-capable
# device(s) is/are busy or unavailable") then stops the job in seconds with a clear hint.
if ! container python -c "import torch; torch.zeros(1).cuda()" >/dev/null 2>&1; then
    echo "[$(now)] GPU ${CUDA_VISIBLE_DEVICES:-?} on $(hostname) is not usable."
    echo "Resubmit avoiding this node, e.g.:  sbatch --exclude=$(hostname) --gres=gpu:a100:1 hpc/train_nyc.sbatch"
    exit 1
fi
hms() { printf '%dh %02dm %02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }

# Connectivity experiment change: L3 version and its model / output folder name
SPATIAL_LOSS=${SPATIAL_LOSS:-original}
case "$SPATIAL_LOSS" in
    original) RUN_NAME=${RUN_NAME:-NYC} ;;
    soft) RUN_NAME=${RUN_NAME:-NYC_soft} ;;
    *) echo "SPATIAL_LOSS must be original or soft, not '$SPATIAL_LOSS'"; exit 1 ;;
esac
echo "L3: $SPATIAL_LOSS, model repo/results/$RUN_NAME/, trajectories repo/generate_data/$RUN_NAME/"
SPATIAL=(--spatial_loss "$SPATIAL_LOSS" --run_name "$RUN_NAME")

# Road embedding, only if it wasn't made locally (train_road_embed.py, same settings as the pipeline).
if [ ! -f repo/data/NYC/graph/road_embed.txt ]; then
    echo "[$(now)] repo/data/NYC/graph/road_embed.txt is missing: training the road embedding"
    EMBED_START=$SECONDS
    container python train_road_embed.py --data-dir ./data/NYC
    echo "[$(now)] road embedding done in $(hms $((SECONDS - EMBED_START)))"
fi

START=$SECONDS
if [ "${GENERATE_ONLY:-0}" = 1 ]; then
    [ -f "repo/results/$RUN_NAME/val-best-model.pt" ] || { echo "GENERATE_ONLY=1 but repo/results/$RUN_NAME/val-best-model.pt is missing"; exit 1; }
    echo "[$(now)] GENERATE_ONLY=1: skipping training, using repo/results/$RUN_NAME/val-best-model.pt"
else
    echo "[$(now)] training"
    container python multi_main.py --dataset NYC --epochs 1000 "${SPATIAL[@]}" "$@"
fi
TRAIN_S=$((SECONDS - START))
echo "[$(now)] training done in $(hms $TRAIN_S)"

# generate_data.py appends to generate_data/<name>/<length>.txt, so clear old output first.
echo "[$(now)] generating trajectories"
rm -rf "repo/generate_data/$RUN_NAME"
container python generate_data.py --dataset NYC --epochs 1000 "${SPATIAL[@]}" --out_name "$RUN_NAME" "$@"
GEN_S=$((SECONDS - START - TRAIN_S))
echo "[$(now)] generation done in $(hms $GEN_S)"

TOTAL_S=$((SECONDS - START))
echo "[$(now)] total (training + generation): $(hms $TOTAL_S)"

# One line per run, kept next to the model so the times can be compared later.
TIMES=repo/results/$RUN_NAME/run_times.txt
[ -f "$TIMES" ] || echo "finished,job_id,gpu,options,training,generation,total" > "$TIMES"
echo "$(now),${SLURM_JOB_ID:-none},$GPU,\"--spatial_loss $SPATIAL_LOSS $*\",$(hms $TRAIN_S),$(hms $GEN_S),$(hms $TOTAL_S)" >> "$TIMES"

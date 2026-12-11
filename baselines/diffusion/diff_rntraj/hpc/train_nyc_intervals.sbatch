#!/bin/bash
#SBATCH --job-name=diffrntraj_nyc_intervals
#SBATCH --partition=gpuqm
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Diff-RNTraj on NYC at several sampling intervals (seconds between points), each in its own folders.
# For every interval N it trains one model and generates two sets with it:
#
#   data      repo/data/NYC              (15 s, the default pipeline output)
#             repo/data/NYC_<N>s         (other intervals: run_diffrntraj_pipeline.py --step-s N)
#   model     repo/results/NYC_<N>s/                   val-best-model.pt, losses, run_times.txt, notes.txt
#   output    repo/generate_data/NYC_<N>s_train_length/   lengths sampled from gen_train (one per training piece)
#             repo/generate_data/NYC_<N>s_test_matched/   lengths of gen_test (one per test piece)
#
# Submit from the diff_rntraj folder:
#   sbatch hpc/train_nyc_intervals.sbatch                              # 15 s and 5 s, one after the other
#   sbatch --export=ALL,INTERVALS=5 hpc/train_nyc_intervals.sbatch     # one interval per job (run in parallel)
#   sbatch --export=ALL,INTERVALS="15 5 10" hpc/train_nyc_intervals.sbatch
#
# Connectivity experiment change: spatial validity loss (L3, see the README). SPATIAL_LOSS picks the version, one or both.
#   original  the authors' L3: it adds a count with no gradient, so the model never learns from it (every
#             run so far). Folders as above: results/NYC_<N>s/, generate_data/NYC_<N>s_*
#   soft      L3 with a gradient. Folders with _soft: results/NYC_<N>s_soft/, generate_data/NYC_<N>s_soft_*
#   sbatch --export=ALL,INTERVALS=15,SPATIAL_LOSS=soft hpc/train_nyc_intervals.sbatch              # soft only
#   sbatch --export=ALL,INTERVALS=15,SPATIAL_LOSS="original soft" hpc/train_nyc_intervals.sbatch   # both, in turn
# Its settings go in as extra arguments (--spatial_weight 1.0 --spatial_topk 8 --spatial_tau 0.1 by default);
# RUN_TAG is added to the folder names to keep runs with other settings apart, e.g.
#   sbatch --export=ALL,INTERVALS=15,SPATIAL_LOSS=soft,RUN_TAG=_w0.1 hpc/train_nyc_intervals.sbatch --spatial_weight 0.1
#
# Training is skipped when repo/results/NYC_<N>s/val-best-model.pt already exists (then the job only
# generates), unless RETRAIN=1. To reuse a model trained by train_nyc.sbatch, copy it first, e.g.
#   cp -r repo/results/NYC repo/results/NYC_15s
# The road embedding (window 10, the train_road_embed.py defaults) is trained when a data folder has none.
# Extra arguments go to multi_main.py and generate_data.py, e.g.  sbatch hpc/train_nyc_intervals.sbatch --epochs 5
#
# Connectivity experiment change: road decoding at generation. DECODE (default argmax, the original) is one or more of argmax and graph
# (generate_data.py --decode graph: the most similar road sequence that only moves along UTGraph edges; baseline
# README). graph outputs get a _graph suffix (_graph_k<K> with DECODE_TOPK=K, default 8 candidates per point), e.g.
# generate_data/NYC_15s_soft_w0.1_graph_test_matched. GEN_LENGTHS picks the generation sets (default
# "gen_train gen_test"). Re-decoding an existing model with test lengths only (training is skipped because the
# model exists):
#   sbatch --export=ALL,INTERVALS=15,SPATIAL_LOSS=soft,RUN_TAG=_w0.1_p100,DECODE=graph,GEN_LENGTHS=gen_test \
#       hpc/train_nyc_intervals.sbatch --spatial_weight 0.1
#
# Connectivity experiment change: road embedding window. EMBED_WINDOW (default 10, the existing graph/road_embed.txt) trains and uses
# graph/road_embed_w<W>.txt with that skip-gram window when it is not 10 (passed to both scripts as --road_embed),
# e.g. EMBED_WINDOW=2 for an embedding where similar roads are direct neighbours. Use a new RUN_TAG for it.

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/URBAN-SYN/baselines/diffusion/diff_rntraj}"
[ -f diffrntraj.sif ] || { echo "diffrntraj.sif not found in $PWD - submit from the diff_rntraj folder"; exit 1; }

INTERVALS=${INTERVALS:-"15 5"}
RETRAIN=${RETRAIN:-0}
# Connectivity experiment change: SPATIAL_LOSS, DECODE, DECODE_TOPK and EMBED_WINDOW (see the header)
SPATIAL_LOSS=${SPATIAL_LOSS:-original}
RUN_TAG=${RUN_TAG:-}
DECODE=${DECODE:-argmax}
DECODE_TOPK=${DECODE_TOPK:-8}
GEN_LENGTHS=${GEN_LENGTHS:-"gen_train gen_test"}
EMBED_WINDOW=${EMBED_WINDOW:-10}
for D in $DECODE; do
    case "$D" in argmax|graph) ;; *) echo "DECODE: '$D' is not argmax or graph"; exit 1 ;; esac
done
# Connectivity experiment change: output suffix of decoding $1
decode_tag() { if [ "$1" = argmax ]; then echo ""; elif [ "$DECODE_TOPK" = 8 ]; then echo _graph; else echo "_graph_k$DECODE_TOPK"; fi; }
if [ "$EMBED_WINDOW" = 10 ]; then EMBED=road_embed.txt; else EMBED=road_embed_w${EMBED_WINDOW}.txt; fi
for L in $GEN_LENGTHS; do
    case "$L" in gen_train|gen_test) ;; *) echo "GEN_LENGTHS: '$L' is not gen_train or gen_test"; exit 1 ;; esac
done
for SL in $SPATIAL_LOSS; do
    case "$SL" in original|soft) ;; *) echo "SPATIAL_LOSS: '$SL' is not original or soft"; exit 1 ;; esac
done
RUN=$(command -v apptainer || command -v singularity)
now() { date '+%Y-%m-%d %H:%M:%S'; }
hms() { printf '%dh %02dm %02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
data_dir() { if [ "$1" = 15 ]; then echo NYC; else echo "NYC_${1}s"; fi; }
# results/ and generate_data/ name of interval $1 with L3 version $2
run_name() { if [ "$2" = soft ]; then echo "NYC_${1}s_soft${RUN_TAG}"; else echo "NYC_${1}s${RUN_TAG}"; fi; }
container() {
    "$RUN" exec --nv --env PYTHONUNBUFFERED=1 --bind "$PWD/repo:/workspace/repo" --pwd /workspace/repo diffrntraj.sif "$@"
}
# trajectories in a generation folder (each starts with a "#" line)
count_generated() { cat "repo/generate_data/$1"/*.txt 2>/dev/null | grep -c '^#' || true; }
# pieces in a real data folder (gen_train / gen_test)
count_real() {
    container python -c "import pickle; d = pickle.load(open('$1/eid_seqs.bin', 'rb')); print(sum(len(v) for v in d.values()))"
}

# Check every interval's data before spending GPU time on any of them.
for N in $INTERVALS; do
    D=repo/data/$(data_dir "$N")
    for f in gen_train/eid_seqs.bin gen_test/eid_seqs.bin gen_test/length_distri.npy graph/graph_edge.edgelist extra_file/new2raw_rid.json; do
        [ -f "$D/$f" ] || { echo "$N s: $D/$f is missing - run the pipeline locally (python run_diffrntraj_pipeline.py --step-s $N) and upload $D"; exit 1; }
    done
done

nvidia-smi
echo "Node $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-unset}, intervals: $INTERVALS, L3: $SPATIAL_LOSS, road embedding: $EMBED, decoding: $DECODE, extra arguments: ${*:-none}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'NR==1' || true)
if ! container python -c "import torch; torch.zeros(1).cuda()" >/dev/null 2>&1; then
    echo "[$(now)] GPU ${CUDA_VISIBLE_DEVICES:-?} on $(hostname) is not usable."
    echo "Resubmit avoiding this node, e.g.:  sbatch --exclude=$(hostname -s) hpc/train_nyc_intervals.sbatch"
    exit 1
fi

for N in $INTERVALS; do
for SL in $SPATIAL_LOSS; do
    DATA=$(data_dir "$N")
    RUN_NAME=$(run_name "$N" "$SL")
    MODEL=repo/results/$RUN_NAME
    COMMON=(--dataset NYC --epochs 1000 --data_dir "./data/$DATA/" --run_name "$RUN_NAME" --spatial_loss "$SL" --road_embed "$EMBED")
    echo
    echo "=============================== ${N} s, L3 $SL: data/$DATA -> results/$RUN_NAME ==============================="
    mkdir -p "$MODEL"
    TIMES=$MODEL/run_times.txt
    [ -f "$TIMES" ] || echo "finished,job_id,gpu,interval_s,step,time,trajectories,real_pieces" > "$TIMES"
    log_time() { echo "$(now),${SLURM_JOB_ID:-none},$GPU,$N,$1,$(hms "$2"),$3,$4" >> "$TIMES"; }

    # 1. road embedding, only if this data folder has none (connectivity experiment change: window EMBED_WINDOW)
    if [ ! -f "repo/data/$DATA/graph/$EMBED" ]; then
        echo "[$(now)] data/$DATA/graph/$EMBED is missing: training the road embedding (window $EMBED_WINDOW)"
        T=$SECONDS
        container python train_road_embed.py --data-dir "./data/$DATA" --window-size "$EMBED_WINDOW" --output-name "$EMBED"
        log_time "road_embedding_w$EMBED_WINDOW" $((SECONDS - T)) "" ""
    fi

    # 2. training (skipped when the model exists, unless RETRAIN=1)
    if [ -f "$MODEL/val-best-model.pt" ] && [ "$RETRAIN" != 1 ]; then
        echo "[$(now)] $MODEL/val-best-model.pt exists: skipping training (RETRAIN=1 to train again)"
    else
        echo "[$(now)] training on data/$DATA"
        T=$SECONDS
        container python multi_main.py "${COMMON[@]}" "$@"
        log_time training $((SECONDS - T)) "" "$(count_real "data/$DATA/gen_train")"
        echo "[$(now)] training done in $(hms $((SECONDS - T)))"
    fi
    {
        echo "$(now) job ${SLURM_JOB_ID:-none}: interval ${N} s, data data/$DATA, model $MODEL, L3 $SL, extra arguments: ${*:-none}"
        echo "  $EMBED md5 $(md5sum "repo/data/$DATA/graph/$EMBED" | cut -d' ' -f1)"
        echo "  decoding: $DECODE (top $DECODE_TOPK for graph), lengths: $GEN_LENGTHS"
    } >> "$MODEL/notes.txt"

    # 3. generation: training lengths, then test lengths (each into its own folder), for each DECODE
    #    (connectivity experiment change)
    for DEC in $DECODE; do
    for LENGTHS in $GEN_LENGTHS; do
        if [ "$LENGTHS" = gen_train ]; then OUT=${RUN_NAME}$(decode_tag "$DEC")_train_length; else OUT=${RUN_NAME}$(decode_tag "$DEC")_test_matched; fi
        echo "[$(now)] generating $OUT (lengths from data/$DATA/$LENGTHS, road decoding $DEC)"
        T=$SECONDS
        container python generate_data.py "${COMMON[@]}" --out_name "$OUT" --lengths "$LENGTHS" --decode "$DEC" --decode_topk "$DECODE_TOPK" "$@"
        GOT=$(count_generated "$OUT")
        WANT=$(count_real "data/$DATA/$LENGTHS")
        log_time "generate_${LENGTHS}$(decode_tag "$DEC")" $((SECONDS - T)) "$GOT" "$WANT"
        echo "[$(now)] $OUT: $(ls "repo/generate_data/$OUT" | wc -l) length files, $GOT trajectories (real $LENGTHS: $WANT pieces), $(hms $((SECONDS - T)))"
        [ "$GOT" = "$WANT" ] || echo "WARNING: $OUT has $GOT trajectories but data/$DATA/$LENGTHS has $WANT pieces"
    done
    done
done
done

echo
echo "[$(now)] all intervals done. Outputs:"
for N in $INTERVALS; do for SL in $SPATIAL_LOSS; do
    R=$(run_name "$N" "$SL"); ls -d "repo/results/$R"
    for DEC in $DECODE; do for L in $GEN_LENGTHS; do
        if [ "$L" = gen_train ]; then ls -d "repo/generate_data/${R}$(decode_tag "$DEC")_train_length"; else ls -d "repo/generate_data/${R}$(decode_tag "$DEC")_test_matched"; fi
    done; done
done; done

# Baseline: Diff-RNTraj

This directory contains the adapted Diff-RNTraj baseline used for the NYC trajectory-generation experiments.

The implementation is based on the original Diff-RNTraj repository and keeps the model and training code as close
to the authors' version as practical. NYC is added as a new dataset next to Porto and Chengdu, and a few fixes make
the code work at NYC's scale and with current PyTorch.

## Source

- Original repository: https://github.com/wtl52656/Diff-RNTraj
- Paper: [Diff-RNTraj: A Structure-aware Diffusion Model for Road Network-constrained Trajectory Generation](https://arxiv.org/abs/2402.07369) (IEEE TKDE)
- Local baseline path: `baselines/diffusion/diff_rntraj/repo/`

## Files added for this project

Everything else in `repo/` is the authors' code (changed files are listed under NYC adaptation notes).

- `Dockerfile`, `docker-compose.yml`, `.dockerignore`: the model container (training and generation).
- `hpc/train_nyc.sbatch`: HPC job that trains, then generates.
- `README.md`: this file.
- `repo/build_graph_nyc.py`: builds the NYC road graph from the training trips (edge list instead of `graph_A.csv`).
- `repo/train_road_embed.py`: trains the road embedding (`road_embed.txt`).
- `fmm_scripts/diffrntraj_version/` (in the URBAN-SYN root): the FMM pipeline that makes `repo/data/NYC/`, with
  its own README.
- `data/split_by_user/test_trips.csv` (gitignored): the test trips held out from training (shared by all baselines).

## NYC adaptation notes

Every change in the original code is marked `# Change for Diff-RNTraj (NYC):` with the original lines commented
out above it, so `grep -rn "Change for Diff-RNTraj" repo/` lists them all. Porto and Chengdu work as before.

Changes to the training and generation scripts:

- `--dataset NYC` added with its own map bounds, data folder (`data/NYC/`) and road count; the road count
  (`id_size`) is read from the converted data, so it stays right when the data is rebuilt. The map bounds are the
  bounding box of the NYC road network and need updating if the road network changes.
- Training uses only the training split (`gen_train/`); the shared test trips are held out.
- The learning rate is halved every `epochs / 10` epochs (at least 3) instead of every 3, so long runs keep
  learning. At the default 30 epochs this is the same as before.
- GPU 0 is used by default unless `CUDA_VISIBLE_DEVICES` is already set (e.g. by Slurm); the original hard-coded
  the authors' GPU numbers.
- New options so several runs sit side by side: `--data_dir` (data folder, e.g. `./data/NYC_5s/`), `--run_name`
  (model folder `results/<name>/`), `--spatial_loss` and its settings (see below), and for generation `--out_name`
  (output folder `generate_data/<name>/`) and `--lengths`. Both scripts take all of them; the defaults keep the
  old folders.
- Unused imports that aren't needed for NYC were commented out (`nni`, and `chinese_calendar`, whose holiday
  feature is set to 0 because Chinese holidays don't apply to NYC).

Generation fixes:

- Generates as many trajectories per length (20-100 points) as the test set has (`--lengths gen_test`, the
  default) or the training set (`--lengths gen_train`), and rounds the per-length counts instead of truncating
  them.
- Removed a leftover debug `exit()` that stopped generation after length 39.
- Generation clears the old NYC output first: the original appends to the per-length files, so running it twice
  mixed two runs in one file.
- Road similarity is computed in chunks of 2,048 points, because the full matrix ran out of GPU memory.
- Generated trajectories use the dataset's own road count instead of Porto's hard-coded 13,695, which dropped
  NYC roads with higher IDs.

Sparse road graph:

- The original reads a dense N x N road adjacency matrix (`graph_A.csv`), which is far too large for NYC's ~41,500
  roads. The same graph is now stored as an edge list (`graph_edge.edgelist`), loaded as sorted int64 keys, and the
  constraint loss looks up edges with `torch.isin`. The constraint mask and loss are the same as with the dense
  matrix (checked on a test graph).

Spatial validity loss (L3):

- The paper trains on three losses: L1 (the noise), L2 (the reconstructed trajectory) and L3, the spatial validity
  loss, which counts consecutive generated roads that aren't connected in the road graph (Eq. 21). The authors'
  code finds each point's road with `argmax` and counts the pairs that aren't graph edges. Neither step has a
  gradient, so L3 is a constant in the loss and the model trains on L1 + L2 only; this is open as
  [issue #9](https://github.com/wtl52656/Diff-RNTraj/issues/9) in the original repository, with no answer. L3 only
  changes which epoch is saved as `val-best-model.pt`, because that's chosen by the total loss.
- `--spatial_loss` picks the version (both scripts; `SPATIAL_LOSS` in the HPC jobs):
  - `original` (default): the authors' L3, unchanged, so earlier runs can be reproduced (checked: the same losses
    and gradients as the unmodified code).
  - `soft`: L3 with a gradient. At every point the `--spatial_topk` (8) most similar roads, by cosine similarity
    as in generation, get softmax weights (temperature `--spatial_tau`, 0.1), and L3 is the expected share of
    consecutive pairs that aren't graph edges, times `--spatial_weight` (1.0). As the temperature goes to 0 it is
    the share of invalid pairs, the paper's count divided by the number of pairs. It skips the original's full
    point-by-road similarity matrix, so it needs less GPU memory.
- Both log, per epoch, the share of consecutive roads (argmax, as in the original L3) that aren't graph edges
  (`Invalid Share`) and that stay on the same road (`Same Road Share`), in `logging.txt` and `train_loss.json`.
  Staying on a road is a valid transition, so a falling invalid share with a rising same-road share would mean
  the model avoids jumps by stalling. `Train Const Loss` is L3: the count per batch with `original`, the weighted
  share with `soft`.

Road decoding at generation (graph-constrained decoding):

- The model generates a road vector per point, and the original turns each one into its most similar road on its
  own (argmax), so nothing stops consecutive points from jumping between roads that aren't connected; the soft L3
  only pushes the vectors in training. `generate_data.py --decode graph` picks the whole road sequence at once
  (Viterbi): every point keeps its `--decode_topk` (8) most similar roads, scored by log softmax of cosine
  similarity / `--decode_tau` (0.1), and a move to the next point's road is free if it is a UTGraph edge (a
  transition seen in the training trips, the same graph as L3) or stays on the same road, and costs
  `--decode_penalty` (1,000) otherwise. So it is the most similar sequence with as few invalid moves as possible,
  none when a valid path exists among the candidates. Only the road IDs change, not the positions on the roads,
  and it needs no retraining. `--decode argmax` (default) is the original; `--decode_penalty 0` gives the same
  roads as argmax. Generation prints how many moves had to stay invalid.
- Checked: the same path as an exhaustive search on small random cases, and the same roads as argmax with
  penalty 0. On real test trajectories with noise added to their road vectors, it cut invalid moves from 48% to 13%
  and raised the share of correct roads from 62% to 79% at a medium noise level.
- In the HPC job: `DECODE=graph` (outputs with a `_graph` suffix) and `GEN_LENGTHS` to generate only some sets;
  see `hpc/train_nyc_intervals.sbatch`.

Other:

- In-place tensor update in the diffusion residual block replaced by an out-of-place one (same math); newer
  PyTorch rejects the in-place version during backward.
- Two new scripts: `build_graph_nyc.py` builds the NYC road graph from the training trips only (so test trips
  don't leak into the graph), and `train_road_embed.py` trains the road embedding (node2vec with p = q = 1) in
  NumPy + PyTorch, in the same format as the original.

## Data-split policy

- **Train (`gen_train/`):** all trips except the test trips. Used for training, the road graph and the
  number of trajectories generated per length.
- **Test (`gen_test/`):** the trips in `data/split_by_user/test_trips.csv`, the by-user split shared by all
  baselines, held out so all baselines are evaluated on the same trips.
- **All (`gen_all/`):** train + test, kept for reference.
- **No validation set:** like the original code, training has no validation split. Despite its name,
  `val-best-model.pt` is saved whenever the training loss improves, so it is the epoch with the lowest training
  loss; generation uses it. `train-mid-model.pt` is the last epoch.

## Data and outputs

All data and outputs are gitignored; only the code is committed.

- **Raw input:** the MAT-Dataset NYC moves (`data/nyc_output_tabular/output/enriched_moves.parquet`) and the test
  split (`data/split_by_user/test_trips.csv`).
- **Model input (`repo/data/NYC/`):** made by the FMM pipeline in `fmm_scripts/diffrntraj_version/`: road data and
  road ID maps, the train/test/all trajectory files, the road network, the road graph and the road embedding.
- **Outputs:** the trained model, losses and logs in `repo/results/NYC/`, and the generated trajectories in
  `repo/generate_data/NYC/` (one file per length, 20-100); `results/<run_name>/` and `generate_data/<out_name>/`
  when those options are given.

## Container

Two images, one for each part:

- **FMM pipeline image** (`diffrntraj-fmm:latest`, in `fmm_scripts/diffrntraj_version/`): FMM for map matching,
  built the same way as the TS-TrajGen `fmm_scripts/dockerfile` (same Ubuntu 22.04 packages and FMM commit), and a
  Python environment for the data scripts (osmnx 2.0.7, geopandas, pyogrio, pyarrow, pyyaml, shapely, networkx,
  and torch 2.7.1 with CUDA 11.8 for the road embedding). It builds everything training needs in `repo/data/NYC/`.
  The TS-TrajGen FMM container isn't needed here and is not changed.
- **Model image** (`diffrntraj:latest`, in this folder): Python 3.11, gdal, rtree, networkx < 3, pandas,
  scikit-learn and torch 2.7.1 with CUDA 11.8. It runs training and generation. It's separate because the model
  needs networkx < 3, while osmnx needs a newer version.

Both `docker-compose.yml` files mount the whole URBAN-SYN folder, so code changes don't need a rebuild, and both
builds end with an import check of every package. Both can use the GPU (`gpus: all`; the FMM image only for the road
embedding), and on the HPC the model image runs as an Apptainer `.sif`.

## How to run

1. **FMM pipeline: run it locally** (it downloads OpenStreetMap data, so it needs internet). It turns the NYC data
   into `repo/data/NYC/`. Only rerun it when the data or FMM settings change.
2. **Training and generation: on the HPC** with `hpc/train_nyc.sbatch`, or locally if you prefer.

### 1. FMM pipeline (local, Docker Desktop running)

From the URBAN-SYN folder:
```bash
cd fmm_scripts/diffrntraj_version
python run_diffrntraj_pipeline.py --to embed      # all steps
python run_diffrntraj_pipeline.py --from convert --to embed   # resume from a step
python run_diffrntraj_pipeline.py --dry-run       # print the commands only
```
Every step runs in the FMM pipeline image (`docker compose build` in that folder, or the first run builds it; it
compiles FMM, so it takes a while). Details are in
`fmm_scripts/diffrntraj_version/README.md`.

### 2. Train and generate

**On the HPC:** submit `hpc/train_nyc.sbatch` from this folder, with the image as `diffrntraj.sif` next to it.
The job trains for 1,000 epochs, then generates with the trained model; `GENERATE_ONLY=1` skips training. If
`repo/data/NYC/graph/road_embed.txt` is missing (pipeline run locally only up to the graph step), the job trains the
road embedding first. `SPATIAL_LOSS` picks the L3 version, each in its own folders:
```bash
sbatch hpc/train_nyc.sbatch                                  # original L3 -> repo/results/NYC/, repo/generate_data/NYC/
sbatch --export=ALL,SPATIAL_LOSS=soft hpc/train_nyc.sbatch   # soft L3     -> repo/results/NYC_soft/, repo/generate_data/NYC_soft/
```
`RUN_NAME` changes the folder name (e.g. to keep an existing model), and extra arguments go to both scripts, e.g.
`sbatch --export=ALL,SPATIAL_LOSS=soft,RUN_NAME=NYC_soft_w0.1 hpc/train_nyc.sbatch --spatial_weight 0.1`.

**Locally** (from this folder):
```bash
docker compose build                                                           # once
docker compose run --rm diff-rntraj python multi_main.py --dataset NYC         # train (30 epochs by default)
docker compose run --rm diff-rntraj python generate_data.py --dataset NYC      # generate
```
Generation uses `repo/results/NYC/val-best-model.pt` (the epoch with the lowest training loss; see the data-split
policy) and replaces any earlier output in `repo/generate_data/NYC/`. Pass the same options to both scripts
(e.g. `--epochs`, `--diff_T`) if you change them. With the soft L3:
```bash
docker compose run --rm diff-rntraj python multi_main.py --dataset NYC --spatial_loss soft --run_name NYC_soft
docker compose run --rm diff-rntraj python generate_data.py --dataset NYC --spatial_loss soft --run_name NYC_soft --out_name NYC_soft
```
Graph-constrained road decoding, with an existing model:
```bash
docker compose run --rm diff-rntraj python generate_data.py --dataset NYC --run_name NYC_soft --out_name NYC_soft_graph --decode graph
```

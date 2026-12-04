# Metadata-conditioned Diff-RNTraj on SJSU HPC

Run the original Diff-RNTraj architecture/losses with the existing minimal edits in
`src/urban_syn/diffusion/models/` and the sparse metadata encoder in `conditional/`.
This job does **not** use the joint GNN trainer or the other diffusion modules.
`fmm_scripts/` and the baseline source files remain unchanged.

For WSL code with Windows file transfers and PuTTY access, follow
[WINDOWS_PUTTY.md](WINDOWS_PUTTY.md).

## 1. Copy code and inputs

Place this repository at `~/URBAN-SYN` on HPC. Include these gitignored inputs:

```text
data/split_by_user/enriched_moves_train.parquet
data/split_by_user/enriched_moves_test.parquet
data/split_by_user/test_trips.csv
data/output/weather_enrichment.parquet
fmm_scripts/data/road_network/nyc.gpkg
fmm_scripts/data/fmm/fmm_nyc.{shp,shx,dbf,prj,cpg}
fmm_scripts/data/nyc_ubodt.bin
fmm_scripts/data/nyc_15s_sampled_trajectories.parquet
fmm_scripts/data/nyc_15s_fmm_trip_id_map.csv
fmm_scripts/data/nyc_15s_fmm_gps_points.csv
fmm_scripts/outputs/nyc_15s_fmm_match.csv
```

The user split is authoritative. The runner checks that train/test users are
disjoint, the held-out CSV agrees with the test Parquet, and reused FMM identities
belong to these inputs. The current supplied FMM outputs match this split.
Weather/temperature are joined from `data/output/`; transportation mode comes
from the sampled observations. Missing fields remain masked.

## 2. Build the container once, on a machine with Docker/internet

From the repository root, use the existing image definition containing FMM,
OSMnx, GeoPandas, PyArrow, and PyTorch 2.7.1/CUDA 11.8:

```bash
docker build -f fmm_scripts/diffrntraj_version/Dockerfile \
  -t urban-syn-metadata:latest fmm_scripts/diffrntraj_version
docker save -o metadata-image.tar urban-syn-metadata:latest
scp metadata-image.tar SJSU_ID@coe-hpc1.sjsu.edu:~/URBAN-SYN/
```

On HPC, from `~/URBAN-SYN`:

```bash
mkdir -p logs
apptainer build hpc/metadata/metadata.sif docker-archive://metadata-image.tar
```

Use `singularity` in place of `apptainer` if that is what your cluster provides
(`module avail`; the job recognizes either executable). Do not use the old
model-only `diffrntraj.sif`: it lacks the shared preprocessing dependencies.

## 3. Submit a smoke job, then training

Submit from the repository root. Defaults follow the original baseline job:
`gpuqm`, one H100, 8 CPUs, 64 GB RAM, 48 hours. Check your accessible partitions
with `sinfo -o '%P %G %l'`; override them with `sbatch --partition=... --gres=...`.
See the [SJSU HPC guide](https://www.sjsu.edu/cmpe/current-students/hpc.php).

```bash
cd ~/URBAN-SYN
mkdir -p logs
sbatch hpc/metadata/train_nyc.sbatch --smoke
sbatch hpc/metadata/train_nyc.sbatch --epochs 1000
```

The default `FMM_MODE=convert` reruns the **new** splitter/converter on existing
raw FMM matches. For sampling and map matching from the supplied user split:

```bash
sbatch --export=ALL,FMM_MODE=sample-match hpc/metadata/train_nyc.sbatch --epochs 1000
```

Modes: `existing` consumes prepared Parquet (also upload
`fmm_scripts/outputs/urban_syn_ready/`); `convert` reruns splitting/conversion;
`match` reruns FMM on the existing sampled GPS; `sample-match` resamples both
`data/split_by_user/` Parquets, prepares GPS, runs FMM, splits, and converts.
All modes reuse the shared network and UBODT. They write only to a fresh run
directory under `outputs/metadata/`, including any new FMM outputs.
No road download or shared-network replacement occurs.

Each fresh run builds the baseline's training-only UTGraph and pretrains its
node2vec road embeddings (5 epochs, 64 dimensions, 100 walks/road, length 80,
window 10: existing baseline script defaults). The metadata encoder and
denoiser train together; the metadata encoder needs no separate pretraining.
Defaults retain AdamW, learning rate 0.001, batch size 256, 512 channels,
10 residual layers, 500 diffusion steps, gradient clipping 1, and the baseline
StepLR schedule. The lowest **training** loss selects `best.pt`; there is no
validation split. The original non-differentiable connectivity loss is retained.

Useful options after the `.sbatch` filename:

```text
--batch-size 64                         # reduce memory use
--embedding-epochs 1                    # shorter road pretraining
--channels 256 --residual-layers 4       # explicitly smaller model
--include-poi                           # also upload data/output/stops.parquet
                                        # and enriched_occasional.parquet
--condition '{"transportation_mode":"bus","temperature":20}'
--unconditional                        # generate with all fields absent
```

`--smoke` uses a tiny model, 2 training batches and 4 generated trajectories;
its results are execution checks, not quality or HPC performance estimates.

## 4. Outputs and measured times

For job `12345`, outputs are in `outputs/metadata/job-12345/`:

| File | Contents |
| --- | --- |
| `report.json` | Status, options, selected epoch, diagnostic scores, and timings |
| `epochs.jsonl` | Per-epoch losses and elapsed seconds |
| `best.pt`, `last.pt` | Conditioned model/encoder, architecture, metadata schema, input hashes |
| `generated/<length>.txt` | Baseline format: trajectory header, then latitude, longitude, model road ID, position |
| `generated/trajectories.parquet` | Generated GPS, shared/model road IDs, moving rates, decoded positions, conditioning, source identity, reference GPS |
| `dataset/`, `metadata/`, `fmm/` | Aligned baseline inputs, metadata, and run-specific preprocessing outputs |

Generation defaults to the exact held-out length counts and each held-out
record's available metadata. It does not feed reference roads/GPS into sampling.
`--condition` overrides the metadata request; `--unconditional` omits it.
No post-generation routing/repair is added. Padding predictions remain visible
as `(0,0)` in GPS exports and are counted in the diagnostics.
GPS export uses the baseline's distance/interpolation formula on copied points
to avoid its distance helper mutating the road geometry. Offsets beyond the
geometric endpoint due to length rounding use the final endpoint.

At completion, the log and `report.json` record wall seconds separately for
**preparation, road-embedding pretraining, model/encoder training, generation,
and total**. Generation includes GPS decoding and file export. GPU stages are
synchronized before/after timing. Queue wait and image building are excluded.
No 12-metric evaluation pipeline is invoked.

Generate again from an existing run without retraining:

```bash
sbatch --export=ALL,GENERATE_ONLY=1,RUN_DIR=outputs/metadata/job-12345 \
  hpc/metadata/train_nyc.sbatch --unconditional
```

This verifies checkpoint/input hashes, saves to a new `generation_<id>/generated/`
directory, and records `generation_report.json`. Original generated files are
preserved. Python errors save a failure report; a scheduler kill can leave only
completed-stage timings and the latest checkpoint. Start training in a fresh run
directory rather than overwriting it. Custom input/run/image paths are available
through `--split-dir`, `--output`, and the `IMAGE` environment variable.

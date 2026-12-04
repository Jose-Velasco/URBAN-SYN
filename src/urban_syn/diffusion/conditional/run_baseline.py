"""Train the minimally adapted baseline with sparse metadata and shared FMM data."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..models.factory import make_model
from ..models.diff_util import EDGE_KEY_BASE
from .conditioning import encode_requests, slice_metadata
from .export_baseline import decode_gps, load_geometry
from .metadata import sha256
from .prepare_baseline import prepare, run_script
from .road_inputs import load_road_inputs
from .sparse_metadata import load_sparse_split


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def batches(eids, rates, metadata, batch_size, seed=None, limit=None):
    selections = [(length, start) for length, rows in sorted(eids.items())
                  for start in range(0, len(rows), batch_size)]
    if seed is not None:
        random.Random(seed).shuffle(selections)
    for length, start in selections[:limit]:
        indices = list(range(start, min(start + batch_size, len(eids[length]))))
        yield (eids[length][start:start + batch_size], rates[length][start:start + batch_size],
               slice_metadata(metadata[length], indices), length, indices)


def on_device(metadata, device):
    return {group: {name: value.to(device) for name, value in fields.items()}
            for group, fields in metadata.items()}


def epoch_pass(model, data, embeddings, graph, device, batch_size, seed=None,
               optimizer=None, limit=None):
    model.train(optimizer is not None)
    totals = np.zeros(3)
    count = records = transitions = 0
    for ids, rates, metadata, length, indices in batches(*data[:3], batch_size, seed, limit):
        with torch.set_grad_enabled(optimizer is not None):
            losses = model(graph, embeddings, torch.tensor(ids, device=device, dtype=torch.long),
                           2 * torch.tensor(rates, device=device, dtype=torch.float32) - 1,
                           on_device(metadata, device))
            if not all(torch.isfinite(loss) for loss in losses):
                raise FloatingPointError("Nonfinite baseline loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                sum(losses).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        totals += [loss.item() for loss in losses]
        count += 1
        records += len(indices)
        transitions += len(indices) * (length - 1)
    if not count:
        raise ValueError("No trajectory batches")
    return {"mean_batch_total": float(totals.sum() / count),
            "noise_mse": float(totals[0] / count), "road_embedding_mse": float(totals[2] / count),
            "invalid_transition_fraction": float(totals[1] / transitions) if transitions else None,
            "batches": count, "trajectories": records}


def fingerprints(dataset, metadata):
    return {"road_mapping": sha256(dataset / "extra_file/new2raw_rid.json"),
            "road_embeddings": sha256(dataset / "graph/road_embed.txt"),
            "metadata_manifest": sha256(metadata / "manifest.json")}


def baseline_init(module):
    """Original multi_train.init_weights, without importing its training module."""
    for name, parameter in module.named_parameters():
        if "weight_ih" in name:
            torch.nn.init.xavier_uniform_(parameter)
        elif "weight_hh" in name:
            torch.nn.init.orthogonal_(parameter)
        elif "bias" in name:
            torch.nn.init.zeros_(parameter)


def generate(model, data, embeddings, graph, dataset, output, root, device, args):
    model.eval()
    spatial, roads = load_geometry(root, dataset)
    mapping = json.loads((dataset / "extra_file/new2raw_rid.json").read_text())
    directory = output / "generated"
    directory.mkdir(exist_ok=False)
    rows = data[3]
    lookup = {(int(row.sequence_length), int(row.index_within_length)): row
              for row in rows.itertuples(index=False)}
    generator = torch.Generator(device=device).manual_seed(args.seed)
    graph_cpu = graph.cpu()
    output_rows = []
    invalid_ids = invalid_pairs = pair_count = point_count = clipped = 0
    custom = json.loads(args.condition) if args.condition else None
    for ids, rates, metadata, length, indices in batches(*data[:3], args.batch_size):
        if args.max_generate is not None:
            remaining = args.max_generate - len(output_rows)
            if remaining <= 0:
                break
            indices = indices[:remaining]
            metadata = slice_metadata(metadata, list(range(len(indices))))
        condition = (encode_requests([custom] * len(indices), data[4]["fields"])
                     if custom is not None else metadata)
        if args.unconditional:
            condition = None
        with torch.no_grad():
            predicted, raw_rates = model.generate_data(graph, embeddings, len(indices), length,
                embeddings.shape[1], on_device(condition, device) if condition is not None else None,
                generator=generator)
        if not torch.isfinite(raw_rates).all():
            raise FloatingPointError("Nonfinite generated rates")
        clipped += int(((raw_rates < -1) | (raw_rates > 1)).sum())
        normalized = ((raw_rates.clamp(-1, 1) + 1) / 2).cpu().tolist()
        predicted = predicted.cpu()
        pairs = predicted[:, :-1] * EDGE_KEY_BASE + predicted[:, 1:]
        invalid_pairs += int((~torch.isin(pairs, graph_cpu)).sum())
        pair_count += pairs.numel()
        invalid_ids += int(((predicted <= 0) | (predicted >= len(embeddings))).sum())
        point_count += predicted.numel()
        with (directory / f"{length}.txt").open("a") as stream:
            for sequence, values, index in zip(predicted.tolist(), normalized, indices):
                source = lookup[length, index]
                gps, positions = decode_gps(sequence, values, spatial, roads)
                reference_ids = data[0][length][index]
                reference_rates = data[1][length][index]
                reference_gps, _ = decode_gps(reference_ids, reference_rates, spatial, roads)
                request = {field["name"]: getattr(source, field["name"])
                           if getattr(source, f"{field['name']}_available") else None
                           for field in data[4]["fields"]}
                stream.write(f"#, trajectory num :{len(output_rows)}\n")
                for point, road_id, position in zip(gps, sequence, positions):
                    stream.write(f"{point[0]}, {point[1]}, {road_id}, {position}\n")
                output_rows.append({"fmm_id": int(source.fmm_id), "uid": source.uid, "tid": source.tid,
                    "model_road_ids": sequence, "edge_ids": [mapping.get(str(value), -1) for value in sequence],
                    "rates": values, "positions": positions, "gps": gps, "reference_gps": reference_gps,
                    "start_timestamp": int(source.start_timestamp), "interval_seconds": 15,
                    "conditioning_json": json.dumps({} if args.unconditional else custom if custom is not None else request)})
    if not output_rows:
        raise ValueError("No generated trajectories")
    pd.DataFrame(output_rows).to_parquet(directory / "trajectories.parquet", index=False)
    return {"trajectories": len(output_rows), "points": point_count,
            "invalid_or_padding_id_rate": invalid_ids / point_count,
            "invalid_training_graph_transition_rate": invalid_pairs / pair_count if pair_count else None,
            "clipped_rate_fraction": clipped / point_count,
            "conditioning": "unconditional" if args.unconditional else custom if custom is not None else args.generation_split}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[4])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, help="Default: ROOT/data/split_by_user")
    p.add_argument("--fmm-mode", choices=("existing", "convert", "match", "sample-match"), default="existing")
    p.add_argument("--include-poi", action="store_true")
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--channels", type=int, default=512)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--residual-layers", type=int, default=10)
    p.add_argument("--condition-dim", type=int, default=8)
    p.add_argument("--embedding-dim", type=int, default=64)
    p.add_argument("--embedding-epochs", type=int, default=5)
    p.add_argument("--embedding-walks", type=int, default=100)
    p.add_argument("--embedding-walk-length", type=int, default=80)
    p.add_argument("--embedding-window", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--generation-split", choices=("gen_train", "gen_test"), default="gen_test")
    condition = p.add_mutually_exclusive_group()
    condition.add_argument("--condition", help='Fixed raw metadata JSON, e.g. {"transportation_mode":"bus"}')
    condition.add_argument("--unconditional", action="store_true")
    p.add_argument("--max-batches", type=int, help="Limit train/evaluation batches for diagnostics")
    p.add_argument("--max-generate", type=int)
    p.add_argument("--smoke", action="store_true", help="Tiny model and pretraining; never a quality benchmark")
    return p


def main():
    args = parser().parse_args()
    if args.smoke:
        args.epochs, args.channels, args.steps, args.residual_layers = 1, 8, 2, 1
        args.embedding_dim, args.embedding_epochs, args.embedding_walks = 4, 1, 1
        args.embedding_walk_length, args.embedding_window = 4, 1
        args.batch_size, args.max_batches, args.max_generate = 2, 2, 4
    for name in ("epochs", "batch_size", "channels", "steps", "residual_layers", "condition_dim",
                 "embedding_dim", "embedding_epochs", "embedding_walks", "embedding_window",
                 "embedding_walk_length", "max_batches", "max_generate"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive")
    if args.channels < 4 or args.lr <= 0 or not np.isfinite(args.lr):
        raise ValueError("channels >= 4 and positive finite learning rate required")
    if args.embedding_window >= args.embedding_walk_length:
        raise ValueError("embedding-window must be smaller than embedding-walk-length")
    root, output = args.root.resolve(), args.output.resolve()
    if output.is_relative_to(root / "fmm_scripts"):
        raise ValueError("Output must be outside fmm_scripts")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.zeros(1, device=device)  # Fail before preparation if the allocated GPU is unusable.
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    output.mkdir(parents=True, exist_ok=args.generate_only)
    report_path = output / ("generation_report.json" if args.generate_only else "report.json")
    report = {"status": "running", "smoke": args.smoke, "timings_seconds":
              {"pretraining": 0.0, "training": 0.0} if args.generate_only else {},
              "skipped_stages": ["preparation", "pretraining", "training"] if args.generate_only else [],
              "job_id": os.environ.get("SLURM_JOB_ID"), "device": str(device),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}
    start = time.perf_counter()
    def timed(name, function):
        synchronize(device)
        before = time.perf_counter()
        try:
            return function()
        finally:
            synchronize(device)
            report["timings_seconds"][name] = time.perf_counter() - before
            write_json(report_path, report)
    try:
        if args.generate_only:
            dataset, metadata = output / "dataset", output / "metadata"
            generation_output = output / f"generation_{time.time_ns()}"
            generation_output.mkdir()
        else:
            dataset, metadata = timed("preparation", lambda: prepare(
                root, output, args.fmm_mode, args.include_poi, args.split_dir))
            timed("pretraining", lambda: run_script(root,
                "baselines/diffusion/diff_rntraj/repo/train_road_embed.py", "--data-dir", dataset,
                "--dimensions", args.embedding_dim, "--epochs", args.embedding_epochs,
                "--num-walks", args.embedding_walks, "--walk-length", args.embedding_walk_length,
                "--window-size", args.embedding_window, "--seed", args.seed, "--device", args.device))
            generation_output = output
        embeddings, graph = load_road_inputs(dataset)
        embeddings, graph = embeddings.to(device), graph.to(device)
        binding = fingerprints(dataset, metadata)
        training = load_sparse_split(dataset, metadata, "gen_train")
        config = {"channels": args.channels, "steps": args.steps, "pre_dim": embeddings.shape[1],
                  "residual_layers": args.residual_layers, "condition_dim": args.condition_dim,
                  "metadata_fields": training[4]["fields"], "all_dropout": .1, "field_dropout": .1,
                  "beta_start": 1e-4, "beta_end": .02}
        if not args.generate_only:
            model = make_model(config).to(device)
            model.apply(baseline_init)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, max(3, args.epochs // 10), gamma=.5)
            def train():
                best = float("inf")
                for epoch in range(args.epochs):
                    before = time.perf_counter()
                    scores = epoch_pass(model, training, embeddings, graph, device, args.batch_size,
                                        args.seed + epoch, optimizer, args.max_batches)
                    scheduler.step()
                    checkpoint = {"config": config, "state_dict": model.state_dict(), "epoch": epoch + 1,
                                  "fingerprints": binding, "selection": "lowest training mean batch loss",
                                  "training_scores": scores}
                    torch.save(checkpoint, output / "last.pt")
                    if scores["mean_batch_total"] < best:
                        best = scores["mean_batch_total"]
                        torch.save(checkpoint, output / "best.pt")
                    synchronize(device)
                    event = {"epoch": epoch + 1, "seconds": time.perf_counter() - before, **scores}
                    with (output / "epochs.jsonl").open("a") as stream:
                        stream.write(json.dumps(event) + "\n")
                    print(json.dumps(event), flush=True)
            timed("training", train)
        checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=True)
        if checkpoint["fingerprints"] != binding:
            raise ValueError("Checkpoint road mapping, embeddings, or metadata differ")
        model = make_model(checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        report["selected_epoch"] = checkpoint["epoch"]
        held_out = load_sparse_split(dataset, metadata, "gen_test")
        report["held_out_scores"] = timed("held_out_scoring", lambda: epoch_pass(
            model, held_out, embeddings, graph, device, args.batch_size, limit=args.max_batches))
        generation_data = held_out if args.generation_split == "gen_test" else training
        report["generation_scores"] = timed("generation", lambda: generate(model, generation_data,
            embeddings, graph, dataset, generation_output, root, device, args))
        report["generated_directory"] = str(generation_output / "generated")
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["timings_seconds"]["total"] = time.perf_counter() - start
        write_json(report_path, report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

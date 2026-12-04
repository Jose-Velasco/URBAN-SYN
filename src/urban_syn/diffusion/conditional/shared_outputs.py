"""Adapt shared FMM outputs to the conditional pipeline's legacy dataset contract.

The reference dataset must already use the same shared road network. Its road
mapping and learned graph artifacts are preserved, never regenerated.

Run ``python -m urban_syn.diffusion.conditional.shared_outputs --help`` for
input paths. Pass the resulting directory as the existing consumers' --dataset
and its trip_map.csv as --trip-map; keep --fmm-matches and --test-trips unchanged.
"""
import argparse
import json
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .metadata import SPLITS, replay_alignment
from .sparse_metadata import _timestamp_seconds

IDENTITY = ["uid", "tid", "move_id", "piece"]
MODE_NAMES = {0: "walk", 1: "bike", 2: "bus", 3: "car", 4: "subway", 5: "train", 6: "taxi"}


def read_shared_trip_map(trip_map, sampled):
    """Recover complete piece metadata, including pieces with failed FMM matches."""
    identities = pd.read_csv(trip_map, dtype={name: str for name in IDENTITY[:3]})
    required = {"fmm_id", *IDENTITY}
    if not required.issubset(identities) or identities[list(required)].isna().any().any():
        raise ValueError("Shared trip map requires fmm_id, uid, tid, move_id, piece")
    if (identities.fmm_id <= 0).any() or (identities.fmm_id % 1 != 0).any():
        raise ValueError("Shared trip map requires positive integer fmm_id values")
    if identities.fmm_id.duplicated().any() or identities.duplicated(IDENTITY).any():
        raise ValueError("Duplicate trajectory identity in shared map")
    points = pd.read_parquet(sampled)
    if not {*IDENTITY, "datetime"}.issubset(points):
        raise ValueError("Sampled GPS requires complete move/piece identities and datetime")
    if points[IDENTITY].isna().any().any():
        raise ValueError("Sampled GPS contains missing identities")
    for name in IDENTITY[:3]:
        points[name] = points[name].astype(str)
    points["_seconds"] = _timestamp_seconds(points.datetime, "sampled GPS datetime")
    grouped = points.groupby(IDENTITY, sort=False)
    metadata = grouped._seconds.agg(start_timestamp="min", end_timestamp="max", num_points="size")
    if "label" in points:
        if (grouped.label.nunique(dropna=False) > 1).any():
            raise ValueError("Sampled GPS has conflicting mode labels within a piece")
        labels = grouped.label.first()
        metadata["label"] = labels.map(lambda value: MODE_NAMES.get(value, value))
    joined = identities.merge(metadata.reset_index(), on=IDENTITY, how="left",
                              validate="one_to_one", indicator=True, sort=False)
    if (joined._merge != "both").any() or len(joined) != len(metadata):
        raise ValueError("Shared trip map and sampled GPS piece identities differ")
    return joined.drop(columns="_merge").rename(columns={"fmm_id": "id"})


def adapt_shared_outputs(dataset, train_sequences, test_sequences, trip_map, sampled,
                         fmm_matches, test_trips, output):
    """Write a new legacy dataset and rich trip_map.csv, verified by exact replay.

    ``dataset`` supplies existing extra_file/ road mappings and graph/ artifacts
    for this network. Prepared Parquet rates retain their float64 precision.
    The original raw FMM order determines combined-split bucket ordering.
    """
    dataset, output = Path(dataset), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new compatibility dataset directory: {output}")
    identities = read_shared_trip_map(trip_map, sampled)
    mapping = json.loads((dataset / "extra_file/raw2new_rid.json").read_text())
    # Reuse only an internally consistent one-based mapping; edge_id=0 is valid.
    inverse = json.loads((dataset / "extra_file/new2raw_rid.json").read_text())
    if (set(mapping.values()) != set(range(1, len(mapping) + 1)) or
            {str(value): int(key) for key, value in mapping.items()} != inverse):
        raise ValueError("Reference road mappings are inconsistent")
    prepared = {}
    buckets = {split: ({}, {}) for split in SPLITS}
    for split, path in (("gen_train", train_sequences), ("gen_test", test_sequences)):
        frame = pd.read_parquet(path, columns=["fmm_id", "edge_ids", "rates", "num_points"])
        for source_id, edges, rates, length in frame.itertuples(index=False, name=None):
            if pd.isna(source_id) or source_id <= 0 or int(source_id) != source_id:
                raise ValueError("Prepared sequence has an invalid fmm_id")
            source_id = int(source_id)
            if source_id in prepared:
                raise ValueError(f"Duplicate or overlapping prepared fmm_id: {source_id}")
            if length < 1 or not len(edges) == len(rates) == length:
                raise ValueError(f"Prepared sequence length mismatch: {source_id}")
            if not np.isfinite(rates).all() or ((rates < 0) | (rates > 1)).any():
                raise ValueError(f"Prepared rates outside [0, 1]: {source_id}")
            if any(edge < 0 or int(edge) != edge or str(int(edge)) not in mapping for edge in edges):
                raise ValueError(f"Prepared road ID missing from reference mapping: {source_id}")
            prepared[source_id] = (split, [mapping[str(int(edge))] for edge in edges], rates.tolist())
    with Path(fmm_matches).open(encoding="utf-8-sig") as stream:
        header = stream.readline()
    delimiter = next((sep for sep in (";", "\t", "|") if sep in header), ",")
    raw_ids = pd.read_csv(fmm_matches, sep=delimiter, usecols=["id"])["id"]
    seen = set()
    for source_id in raw_ids:
        if source_id not in prepared:
            continue
        if source_id in seen:
            raise ValueError(f"Duplicate accepted FMM identity: {source_id}")
        seen.add(source_id)
        split, ids, rates = prepared[source_id]
        for name in ("gen_all", split):
            eid_buckets, rate_buckets = buckets[name]
            eid_buckets.setdefault(len(ids), []).append(ids)
            rate_buckets.setdefault(len(ids), []).append(rates)
    if seen != prepared.keys():
        raise ValueError("Prepared identities are missing from raw FMM output")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Validate in a staging directory so a failed replay never publishes a dataset.
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        shutil.copytree(dataset / "extra_file", staging / "extra_file")
        identities.to_csv(staging / "trip_map.csv", index=False)
        for split, (eids, rates) in buckets.items():
            folder = staging / split
            folder.mkdir()
            for filename, values in (("eid_seqs.bin", eids), ("rate_seqs.bin", rates)):
                with (folder / filename).open("wb") as stream:
                    pickle.dump(dict(sorted(values.items())), stream, protocol=pickle.HIGHEST_PROTOCOL)
            distribution = np.zeros(max(eids, default=0) + 1, dtype=np.int64)
            for length, sequences in eids.items():
                distribution[length] = len(sequences)
            np.save(folder / "length_distri.npy", distribution)
        aligned, skipped = replay_alignment(staging, staging / "trip_map.csv", fmm_matches, test_trips)
        if (dataset / "graph").is_dir():
            shutil.copytree(dataset / "graph", staging / "graph")
        staging.rename(output)
    return {"trajectories": {split: len(rows) for split, rows in aligned.items()},
            "skipped_fmm_rows": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "train-sequences", "test-sequences", "trip-map", "sampled",
                 "fmm-matches", "test-trips", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(adapt_shared_outputs(**vars(args)), indent=2))


if __name__ == "__main__":
    main()

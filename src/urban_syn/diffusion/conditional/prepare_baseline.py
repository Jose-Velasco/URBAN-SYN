"""Prepare the original Diff-RNTraj storage layout from the shared FMM pipeline."""
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .metadata import sha256
from .shared_outputs import adapt_shared_outputs
from .sparse_metadata import DEFAULT_FIELDS, POI_FIELD, build_sparse_sidecars


def run_script(root, script, *arguments, cwd=None):
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root / "fmm_scripts"),
                                                  os.environ.get("PYTHONPATH", "")])}
    command = [sys.executable, "-B", str(root / script), *map(str, arguments)]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd or root, env=environment, check=True)


def prepare(root, output, mode="existing", include_poi=False, split_dir=None):
    """Reuse or rerun shared preprocessing; write exclusively beneath output.

    Model IDs follow the baseline converter: observed raw edge IDs sorted into
    1..N, including roads observed only in test. Graph edges and all fitted
    metadata statistics use training records only. No PyG/GNN trainer is used.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    split_dir = Path(split_dir).resolve() if split_dir else root / "data/split_by_user"
    fmm = root / "fmm_scripts"
    if output.is_relative_to(fmm):
        raise ValueError("Choose output outside fmm_scripts")
    work = output / "fmm"
    work.mkdir(parents=True, exist_ok=False)
    sampled = fmm / "data/nyc_15s_sampled_trajectories.parquet"
    trip_map = fmm / "data/nyc_15s_fmm_trip_id_map.csv"
    gps = fmm / "data/nyc_15s_fmm_gps_points.csv"
    raw = fmm / "outputs/nyc_15s_fmm_match.csv"
    test_trips = split_dir / "test_trips.csv"
    network = fmm / "data/road_network/nyc.gpkg"
    parents = {}
    move_keys = {}
    for split in ("train", "test"):
        source = pd.read_parquet(split_dir / f"enriched_moves_{split}.parquet", columns=["uid"]).reset_index()
        for name in ("uid", "tid", "move_id"):
            source[name] = source[name].astype(str)
        parents[split] = set(zip(source.uid, source.tid))
        move_keys[split] = set(source[["uid", "tid", "move_id"]].itertuples(index=False, name=None))
    if ({uid for uid, _ in parents["train"]} & {uid for uid, _ in parents["test"]}):
        raise ValueError("Split input users overlap")
    held_out = pd.read_csv(test_trips, dtype={"uid": str, "tid": str})
    if set(zip(held_out.uid, held_out.tid)) != parents["test"]:
        raise ValueError("test_trips.csv differs from the supplied test Parquet")
    if mode == "sample-match":
        sampled, trip_map, gps = (work / name for name in ("sampled.parquet", "trip_map.csv", "gps.csv"))
        parts = []
        for split in ("train", "test"):
            part = work / f"sampled_{split}.parquet"
            run_script(root, "fmm_scripts/urban_syn_extension/sample_trajectories.py",
                       "--config", fmm / "urban_syn_extension/config/nyc.yaml",
                       "--trajectory_parquet", split_dir / f"enriched_moves_{split}.parquet",
                       "--sampled_parquet", part)
            parts.append(pd.read_parquet(part).assign(split=split))
        pd.concat(parts, ignore_index=True).to_parquet(sampled, index=False)
        run_script(root, "fmm_scripts/prepare_fmm_gps.py", "--config", fmm / "config/nyc.yaml",
                   "--trajectory_parquet", sampled, "--gps_output", gps,
                   "--trip_id_map_output", trip_map, "--identity_columns", "uid", "tid", "move_id", "piece")
    source_map = pd.read_csv(trip_map, dtype={"uid": str, "tid": str, "move_id": str})
    if not set(source_map[["uid", "tid", "move_id"]].itertuples(index=False, name=None)) <= (move_keys["train"] | move_keys["test"]):
        raise ValueError("FMM trajectory identities do not belong to the supplied split inputs")
    if mode in ("match", "sample-match"):
        raw = work / "raw_matches.csv"
        tree = ET.parse(fmm / "config/fmm_config_csv_point_urban_syn.xml")
        replacements = {"./input/network/file": fmm / "data/fmm/fmm_nyc.shp",
                        "./input/ubodt/file": fmm / "data/nyc_ubodt.bin",
                        "./input/gps/file": gps, "./output/file": raw}
        for key, path in replacements.items():
            if key != "./output/file" and not path.is_file():
                raise FileNotFoundError(path)
            tree.find(key).text = str(path)
        xml = work / "match.xml"
        tree.write(xml, encoding="utf-8", xml_declaration=True)
        subprocess.run(["fmm", str(xml)], check=True, cwd=work)
    if mode == "existing":
        train = fmm / "outputs/urban_syn_ready/nyc_15s_enriched_moves_train_prepared_road_sequences.parquet"
        test = fmm / "outputs/urban_syn_ready/nyc_15s_enriched_moves_test_prepared_road_sequences.parquet"
    else:
        run_script(root, "fmm_scripts/split_fmm_matches.py", "--config", fmm / "config/nyc.yaml",
                   "--fmm_matches", raw, "--trip_id_map", trip_map, "--test_trips", test_trips,
                   "--output_dir", work, "--prefix", "metadata")
        run_script(root, "fmm_scripts/urban_syn_extension/convert_fmm_sequences.py",
                   "--train_fmm_matches", work / "metadata_train_fmm_matches.csv",
                   "--test_fmm_matches", work / "metadata_test_fmm_matches.csv",
                   "--output_dir", work, "--prefix", "metadata")
        train, test = (work / f"metadata_{split}_prepared_road_sequences.parquet" for split in ("train", "test"))

    observed = sorted({int(edge) for path in (train, test)
                       for sequence in pd.read_parquet(path, columns=["edge_ids"]).edge_ids for edge in sequence})
    roads = gpd.read_file(network, layer="roads")
    if roads.crs is None or roads.crs.to_epsg() != 4326:
        raise ValueError("Shared road network must use EPSG:4326")
    if roads.edge_id.isna().any() or roads.edge_id.duplicated().any():
        raise ValueError("Shared network road IDs must be complete and unique")
    if not set(observed) <= set(roads.edge_id):
        raise ValueError("Prepared sequences reference roads outside the shared GeoPackage")
    raw_roads = {}
    for road in roads.itertuples(index=False):
        geometry = road.geometry
        if geometry is None or geometry.geom_type != "LineString":
            raise ValueError(f"Expected LineString for road {road.edge_id}")
        level = getattr(road, "highway", "unknown")
        raw_roads[str(int(road.edge_id))] = {
            "coords": [[float(y), float(x)] for x, y, *_ in geometry.coords],
            "length": float(road.length), "level": str(level),
        }
    mapping = {str(edge): index for index, edge in enumerate(observed, 1)}
    inverse = {str(index): int(edge) for edge, index in mapping.items()}
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        reference = Path(temporary)
        extra = reference / "extra_file"
        extra.mkdir()
        for name, value in {"raw2new_rid": mapping, "new2raw_rid": inverse,
                            "raw_rn_dict": raw_roads,
                            "rn_dict": {key: raw_roads[str(edge)] for key, edge in inverse.items()}}.items():
            with (extra / f"{name}.json").open("w") as stream:
                json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        alignment = adapt_shared_outputs(reference, train, test, trip_map, sampled, raw, test_trips,
                                         output / "dataset")
    dataset = output / "dataset"
    metadata = output / "metadata"
    build_sparse_sidecars(dataset, dataset / "trip_map.csv", raw, test_trips,
                          root / "data/output/weather_enrichment.parquet", metadata,
                          names=(*DEFAULT_FIELDS, POI_FIELD) if include_poi else DEFAULT_FIELDS,
                          poi_path=root / "data/output/enriched_occasional.parquet" if include_poi else None,
                          stops_path=root / "data/output/stops.parquet" if include_poi else None)
    run_script(root, "baselines/diffusion/diff_rntraj/repo/build_graph_nyc.py", "--data-dir", dataset)
    manifest = {"mode": mode, "alignment": alignment,
                "mapping_policy": "Sorted observed shared edge_id -> model IDs 1..N; 0 padding",
                "graph_policy": "Original baseline UTGraph from gen_train only",
                "network": {"path": str(network), "sha256": sha256(network)},
                "split_sources": {name: {"path": str(path), "sha256": sha256(path)} for name, path in
                    {"train": split_dir / "enriched_moves_train.parquet",
                     "test": split_dir / "enriched_moves_test.parquet", "test_trips": test_trips}.items()},
                "model_road_count": len(observed)}
    (output / "preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dataset, metadata

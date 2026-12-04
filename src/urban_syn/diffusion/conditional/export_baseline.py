"""CPU export of baseline moving rates to GPS and original per-length text files."""
import importlib.util
import json


def load_geometry(root, dataset):
    # Use the baseline's geographic math without importing its CUDA-only exporter.
    path = root / "baselines/diffusion/diff_rntraj/repo/common/spatial_func.py"
    spec = importlib.util.spec_from_file_location("metadata_baseline_spatial", path)
    spatial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(spatial)
    roads = json.loads((dataset / "extra_file/rn_dict.json").read_text())
    for road in roads.values():
        road["points"] = [spatial.SPoint(*point) for point in road["coords"]]
        # The baseline distance() swaps its arguments' coordinates in place.
        # Pass copies so computing lengths cannot reverse/corrupt road geometry.
        road["segment_lengths"] = [spatial.distance(spatial.SPoint(a.lat, a.lng), spatial.SPoint(b.lat, b.lng))
                                   for a, b in zip(road["points"], road["points"][1:])]
    return spatial, roads


def decode_gps(ids, rates, spatial, roads):
    """Match baseline toseq/rate2gps; retain padding as (0,0) for diagnostics.

    If stored road length exceeds geometric length by rounding, use the final
    endpoint instead of the baseline exporter's uninitialized local variable.
    """
    last_id, position = None, 0.0
    coordinates, positions = [], []
    for road_id, rate in zip(ids, rates):
        position = position + (1 - position) * rate if road_id == last_id else rate
        last_id = road_id
        positions.append(position)
        road = roads.get(str(road_id))
        if road is None:
            coordinates.append([0.0, 0.0])
            continue
        remaining = road["length"] * position
        point = road["points"][-1]
        if position <= 0:
            point = road["points"][0]
        elif position < 1:
            for a, b, distance in zip(road["points"], road["points"][1:], road["segment_lengths"]):
                if distance > 0 and remaining <= distance:
                    point = spatial.cal_loc_along_line(a, b, remaining / distance)
                    break
                remaining -= distance
        coordinates.append([point.lat, point.lng])
    return coordinates, positions

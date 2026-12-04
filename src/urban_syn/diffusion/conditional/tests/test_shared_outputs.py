"""Compatibility checks against the unchanged conditional sidecar consumers."""
import json
import unittest

import pandas as pd

from . import test_pilot
from ..metadata import read_sequences, replay_alignment
from ..shared_outputs import adapt_shared_outputs
from ..sparse_metadata import build_sparse_sidecars, load_sparse_split


class SharedOutputTests(unittest.TestCase):
    def setUp(self):
        fixture = test_pilot.AlignmentTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.output = fixture.root / "adapted"
        extra = fixture.dataset / "extra_file"
        # Road zero is real, while model zero remains padding.
        (extra / "raw2new_rid.json").write_text('{"0": 1, "11": 2}')
        (extra / "new2raw_rid.json").write_text('{"1": 0, "2": 11}')
        (extra / "raw_rn_dict.json").write_text('{"0": {}, "11": {}}')
        graph = fixture.dataset / "graph"
        graph.mkdir()
        (graph / "road_embed.txt").write_text("2 1\n0 0.5\n1 0.7\n")
        (graph / "graph_edge.edgelist").write_text("0 1 1\n")
        rich = pd.read_csv(fixture.trip_map)
        points = []
        for row in rich.to_dict("records"):
            for step in range(row["num_points"]):
                points.append({**{key: row[key] for key in ("uid", "tid", "move_id", "piece")},
                               "datetime": pd.Timestamp(row["start_timestamp"] + 15 * step, unit="s"),
                               "label": 2})
        self.sampled = fixture.root / "sampled.parquet"
        pd.DataFrame(points).to_parquet(self.sampled, index=False)
        rich[["id", "uid", "tid", "move_id", "piece"]].rename(
            columns={"id": "fmm_id"}).to_csv(fixture.trip_map, index=False)
        matches = pd.read_csv(fixture.fmm, sep=";")
        matches["opath"] = matches.opath.str.replace("10", "0", regex=False)
        matches.to_csv(fixture.fmm, sep=";", index=False)
        self.paths = {}
        for split in ("train", "test"):
            eids, rates = read_sequences(fixture.dataset, f"gen_{split}")
            records = []
            for row in rich.to_dict("records"):
                if (row["id"] == 4) != (split == "test"):
                    continue
                length = row["num_points"]
                records.append({"fmm_id": row["id"], "edge_ids": [0] * length,
                                "rates": rates[length][0], "num_points": length})
            self.paths[split] = fixture.root / f"{split}.parquet"
            pd.DataFrame(records[::-1]).to_parquet(self.paths[split], index=False)

    def adapt(self):
        f = self.fixture
        return adapt_shared_outputs(f.dataset, self.paths["train"], self.paths["test"],
                                    f.trip_map, self.sampled, f.fmm, f.test, self.output)

    def test_adapter_replays_and_feeds_existing_sparse_consumers(self):
        report = self.adapt()
        self.assertEqual(report["trajectories"], {"gen_all": 4, "gen_train": 3, "gen_test": 1})
        f = self.fixture
        rows, _ = replay_alignment(self.output, self.output / "trip_map.csv", f.fmm, f.test)
        self.assertEqual(rows["gen_train"].fmm_id.tolist(), [1, 2, 3])
        self.assertEqual(rows["gen_train"].label.tolist(), ["bus"] * 3)
        self.assertEqual(json.loads((self.output / "extra_file/raw2new_rid.json").read_text())["0"], 1)
        self.assertEqual((self.output / "graph/road_embed.txt").read_bytes(),
                         (f.dataset / "graph/road_embed.txt").read_bytes())
        metadata = f.root / "sparse"
        build_sparse_sidecars(self.output, self.output / "trip_map.csv", f.fmm, f.test,
                              f.weather, metadata)
        eids, rates, _, loaded, _ = load_sparse_split(self.output, metadata)
        self.assertEqual(eids, read_sequences(f.dataset, "gen_train")[0])
        self.assertEqual(rates, read_sequences(f.dataset, "gen_train")[1])
        self.assertEqual(loaded.transportation_mode.tolist(), ["bus"] * 3)
        with self.assertRaises(FileExistsError):
            self.adapt()

    def test_unknown_road_does_not_publish_output(self):
        frame = pd.read_parquet(self.paths["train"])
        frame.at[0, "edge_ids"] = [999] * int(frame.at[0, "num_points"])
        frame.to_parquet(self.paths["train"], index=False)
        with self.assertRaisesRegex(ValueError, "missing from reference mapping"):
            self.adapt()
        self.assertFalse(self.output.exists())

    def test_changed_rate_fails_exact_replay_without_publishing(self):
        frame = pd.read_parquet(self.paths["train"])
        values = frame.at[0, "rates"].copy()
        values[0] = 0.5
        frame.at[0, "rates"] = values
        frame.to_parquet(self.paths["train"], index=False)
        with self.assertRaisesRegex(ValueError, "exact conversion replay failed"):
            self.adapt()
        self.assertFalse(self.output.exists())

    def test_missing_sampled_piece_is_rejected(self):
        frame = pd.read_parquet(self.sampled)
        frame[frame.uid != 3].to_parquet(self.sampled, index=False)
        with self.assertRaisesRegex(ValueError, "piece identities differ"):
            self.adapt()
        self.assertFalse(self.output.exists())

    def test_split_overlap_is_rejected(self):
        train = pd.read_parquet(self.paths["train"])
        test = pd.read_parquet(self.paths["test"])
        pd.concat([test, train.iloc[:1]]).to_parquet(self.paths["test"], index=False)
        with self.assertRaisesRegex(ValueError, "overlapping prepared fmm_id"):
            self.adapt()
        self.assertFalse(self.output.exists())

    def test_supplied_split_membership_must_match_held_out_trips(self):
        train, test = self.paths["train"], self.paths["test"]
        self.paths.update(train=test, test=train)
        with self.assertRaisesRegex(ValueError, "replay length buckets differ"):
            self.adapt()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()

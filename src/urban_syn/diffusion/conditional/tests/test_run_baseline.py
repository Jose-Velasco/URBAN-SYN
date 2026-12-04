"""Aligned batching, baseline training, and generation export regressions."""
import json
import unittest
from argparse import Namespace
from pathlib import Path

import pandas as pd
import torch

from . import test_pilot
from ..export_baseline import decode_gps, load_geometry
from ..run_baseline import batches, epoch_pass, generate
from ..sparse_metadata import build_sparse_sidecars, load_sparse_split
from ...models.factory import make_model


class BaselineRunnerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        fixture = test_pilot.AlignmentTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.root = Path(__file__).resolve().parents[5]
        self.metadata = fixture.root / "sparse"
        build_sparse_sidecars(fixture.dataset, fixture.trip_map, fixture.fmm, fixture.test,
                              fixture.weather, self.metadata)
        self.training = load_sparse_split(fixture.dataset, self.metadata)
        self.config = dict(channels=8, steps=2, pre_dim=4, residual_layers=1,
                           condition_dim=8, metadata_fields=self.training[4]["fields"],
                           all_dropout=.1, field_dropout=.1, beta_start=1e-4, beta_end=.02)
        self.embeddings = torch.randn(3, 4)
        self.embeddings[0].zero_()
        self.graph = torch.tensor([(1 << 32) + 1], dtype=torch.long)

    def test_batches_keep_metadata_alignment_and_remainder(self):
        records = []
        for ids, rates, metadata, length, indices in batches(*self.training[:3], 2, seed=9):
            self.assertEqual(len(ids), len(indices))
            expected = self.training[2][length]
            for group in ("values", "masks"):
                for name, values in metadata[group].items():
                    torch.testing.assert_close(values, expected[group][name][indices])
            records.extend((length, index) for index in indices)
        self.assertEqual(sorted(records), [(3, 0), (3, 1), (3, 2)])

    def test_training_updates_parameters_and_evaluation_does_not(self):
        model = make_model(self.config)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scores = epoch_pass(model, self.training, self.embeddings, self.graph,
                            torch.device("cpu"), 2, seed=42, optimizer=optimizer)
        self.assertEqual(scores["trajectories"], 3)
        self.assertEqual(scores["batches"], 2)
        self.assertTrue(any(not torch.equal(before[name], value) for name, value in model.named_parameters()))
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        epoch_pass(model, self.training, self.embeddings, self.graph, torch.device("cpu"), 2)
        self.assertTrue(all(torch.equal(before[name], value) for name, value in model.named_parameters()))

    def test_export_preserves_counts_ids_and_baseline_moving_positions(self):
        f = self.fixture
        extra = f.dataset / "extra_file"
        (extra / "new2raw_rid.json").write_text('{"1": 10, "2": 11}')
        (extra / "rn_dict.json").write_text(json.dumps({str(index): {
            "coords": [[40., -74.], [40., -73.999]], "length": 85.180373,
            "level": "residential"} for index in (1, 2)}))
        class FixedModel:
            def eval(self):
                return self

            def generate_data(self, graph, embeddings, size, length, dimension, metadata, generator=None):
                return torch.ones(size, length, dtype=torch.long), torch.zeros(size, length)
        output = f.root / "export"
        output.mkdir()
        args = Namespace(seed=42, condition=None, unconditional=False, batch_size=2,
                         max_generate=3, generation_split="gen_train")
        scores = generate(FixedModel(), self.training, self.embeddings, self.graph,
                          f.dataset, output, self.root, torch.device("cpu"), args)
        self.assertEqual(scores["trajectories"], 3)
        self.assertEqual(scores["points"], 9)
        frame = pd.read_parquet(output / "generated/trajectories.parquet")
        self.assertEqual(frame.fmm_id.tolist(), [1, 2, 3])
        self.assertEqual(frame.iloc[0].edge_ids.tolist(), [10, 10, 10])
        self.assertEqual(frame.iloc[0].positions.tolist(), [.5, .75, .875])
        self.assertEqual((output / "generated/3.txt").read_text().count("#, trajectory num"), 3)
        with self.assertRaises(FileExistsError):
            generate(FixedModel(), self.training, self.embeddings, self.graph,
                     f.dataset, output, self.root, torch.device("cpu"), args)

    def test_padding_is_retained_and_geometric_rounding_is_bounded(self):
        extra = self.fixture.dataset / "extra_file"
        (extra / "rn_dict.json").write_text(json.dumps({"1": {
            "coords": [[40., -74.], [40., -73.999]], "length": 1000,
            "level": "residential"}}))
        spatial, roads = load_geometry(self.root, self.fixture.dataset)
        gps, positions = decode_gps([1, 0], [.9, .5], spatial, roads)
        self.assertEqual(gps, [[40., -73.999], [0., 0.]])
        self.assertEqual(positions, [.9, .5])


if __name__ == "__main__":
    unittest.main()

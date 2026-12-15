import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch_geometric.data import Data

from data.features import NODE_FEATURES, load_moments, validate_graph
from data.load_augmentation import augment_load_excitation
from datasets.build_dataset import build_dataset
from datasets.spatial_sampling import SpatialContextSampler
from models.build_model import build_model
from test import build_metrics_report
from training_engine import build_loss, conflict_gated_step, apply_physics_loss_schedule


def fixture(name='realdesign1'):
    positions = torch.tensor([[0., 0.], [0., 2000.], [2000., 0.], [2000., 2000.]])
    physical = torch.tensor([[0, 0, 1, 2], [1, 2, 3, 3]])
    edges = torch.stack([physical.t(), physical.flip(0).t()], dim=1).reshape(-1, 2).t().contiguous()
    y = torch.tensor([[0.], [.001], [.001], [.002]])
    signed = (y[edges[1], 0] - y[edges[0], 0]) / 1e4
    direction = torch.tensor([1., -1.] * 4)
    attributes = torch.stack([torch.full((8,), 1e4), signed.abs(), torch.full((8,), 2000.),
                              torch.ones(8), direction], dim=1)
    features = torch.zeros(4, 12)
    features[:, 1] = 1
    features[:, 3] = features[:, 5] = 1
    features[:, 6:9] = torch.tensor([0., 1e4, 1e4, 2e4])[:, None]
    features[:, 9] = 2
    features[:, 10:] = .1
    features[3, 0] = 2e-7
    reference = y.mean()
    stress = 13554.7939 * (y - reference)
    t = torch.linspace(0, 1, 5)
    target = stress[edges[0]] * (1 - t) + stress[edges[1]] * t
    graph = Data(x=features, pos=positions, edge_index=edges, y=y, edge_y=target,
        edge_attr=attributes.clone(), edge_attr_raw=attributes.clone(), edge_resistance=attributes[:, 0],
        edge_length=attributes[:, 2], edge_current=signed, edge_direction=direction,
        node_current=features[:, :1].clone(), source_node_mask=torch.tensor([True, False, False, False]),
        kcl_edge_mask=torch.arange(8) % 2 == 0, num_nodes=4, design_name=name,
        node_feature_mode='network', node_feature_names=list(NODE_FEATURES),
        moment_metadata=json.dumps(dict(horizons=[224, 3104], power=.95, labels_used=False,
                                       voltage_solve=False, edge_current_used=False)))
    return graph


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)
        self.config = json.loads(Path('config.json').read_text())
        self.graph = fixture()

    def test_encoder_and_decoder_dimensions(self):
        model = build_model(self.config)
        self.assertEqual(tuple(model.node_encoder.weight.shape), (64, 12))
        self.assertEqual(tuple(model.edge_encoder.weight.shape), (64, 5))
        self.assertEqual(model.ir_drop_decoder.net[0].in_features, 384)
        self.assertEqual(model.em_stress_decoder.net[0].in_features, 768)
        ir, em = model(self.graph)
        self.assertEqual(tuple(ir.shape), (4, 1))
        self.assertEqual(tuple(em.shape), (8, 5))

    def test_decoder_context_is_rejected(self):
        self.graph.node_decoder_context = self.graph.x[:, 10:]
        with self.assertRaises(ValueError):
            build_model(self.config)(self.graph)

    def test_reordered_features_are_rejected(self):
        self.graph.node_feature_names = list(reversed(NODE_FEATURES))
        with self.assertRaises(ValueError):
            validate_graph(self.graph)

    def test_moments_do_not_read_labels(self):
        first, scale = load_moments(self.graph)
        changed = self.graph.clone()
        changed.y = torch.randn_like(changed.y)
        changed.edge_y = torch.randn_like(changed.edge_y)
        second, other_scale = load_moments(changed)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(scale, other_scale)

    def test_load_augmentation_preserves_resource_columns(self):
        sampler = SpatialContextSampler(self.graph, 100)
        scaled = augment_load_excitation(sampler.graph, 1.2)
        torch.testing.assert_close(scaled.y, self.graph.y * 1.2)
        torch.testing.assert_close(scaled.x[:, 10:], self.graph.x[:, 10:] * 1.2)
        self.assertTrue(torch.equal(scaled.edge_attr_raw[:, [0, 2, 3, 4]], self.graph.edge_attr_raw[:, [0, 2, 3, 4]]))

    def test_full_tile_matches_full_graph_prediction(self):
        model = build_model(self.config).eval()
        sample = SpatialContextSampler(self.graph, 100).sample()
        with torch.no_grad():
            full, tiled = model(self.graph), model(sample)
        for actual, expected in zip(tiled, full):
            torch.testing.assert_close(actual, expected)

    def test_true_labels_obey_injection_KCL(self):
        loss = build_loss(self.config)
        value = loss.kcl_loss_fn(self.graph.y, self.graph.edge_index, self.graph.edge_resistance,
            node_current=self.graph.node_current, edge_mask=self.graph.kcl_edge_mask,
            node_mask=~self.graph.source_node_mask)
        self.assertLess(float(value), 1e-24)

    def test_physics_schedule(self):
        loss = build_loss(self.config)
        self.assertEqual(apply_physics_loss_schedule(loss, 99, 2., 3., 100, 200), 0.)
        self.assertAlmostEqual(apply_physics_loss_schedule(loss, 100, 2., 3., 100, 200), .005)
        self.assertEqual(apply_physics_loss_schedule(loss, 300, 2., 3., 100, 200), 1.)

    def test_config_preserves_stage_physics_and_CG_policy(self):
        stages = self.config['training_pipeline']
        self.assertTrue(self.config['use_conflict_gated'])
        self.assertEqual(self.config['physics_gradient_ratio'], .002)
        self.assertEqual(stages['pretrain']['lambda_kcl'], 0.)
        self.assertEqual(stages['pretrain']['lambda_pde'], 0.)
        self.assertEqual(stages['finetune']['lambda_kcl'], 1.)
        self.assertEqual(stages['finetune']['lambda_pde'], 1.)
        self.assertEqual(stages['finetune']['physics_warmup_iters'], 100)
        self.assertEqual(stages['finetune']['physics_ramp_iters'], 200)

    def test_CG_update_has_finite_supervised_and_physics_gradients(self):
        config = {**self.config, 'lambda_kcl': 1e-3, 'lambda_pde': 1e-3}
        model, loss = build_model(config), build_loss(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6)
        _, parts = conflict_gated_step(model, optimizer, loss, model(self.graph),
                                      (self.graph.y, self.graph.edge_y), self.graph)
        self.assertGreater(parts['w_l3_kcl'], 0.)
        self.assertGreater(parts['w_l4_pde'], 0.)
        self.assertTrue(np.isfinite(parts['grad_norm']))

    def test_EM_head_refinement_preserves_other_parameters(self):
        model = build_model(self.config).eval()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith('em_stress_decoder.'))
        original = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.LBFGS(model.em_stress_decoder.parameters(), max_iter=2)
        def closure():
            optimizer.zero_grad()
            _, prediction = model(self.graph)
            loss = (prediction - self.graph.edge_y * .1).square().mean()
            loss.backward()
            return loss
        optimizer.step(closure)
        for name, value in original.items():
            if not name.startswith('em_stress_decoder.'):
                self.assertTrue(torch.equal(value, model.state_dict()[name]))

    def test_metrics_use_equal_design_EM_averages(self):
        keys = ['em_rmse_x1e6Pa', 'em_mer_pct', 'em_r2']
        metrics = dict(ir_grid_metrics={key: 0. for key in ['ir_mae_x1e4V', 'ir_f1', 'ir_cc', 'ir_mirde_x1e4V']},
            em_edge_metrics={**{key: 99. for key in keys}, 'macro_over_designs': {key: 2. for key in keys}})
        report = build_metrics_report(metrics)
        self.assertTrue(all(report[key] == 2. for key in keys))

    def test_training_evaluation_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            torch.save({'graph': self.graph}, Path(folder) / 'realdesign1.pt')
            config = {**self.config, 'processed_dir': folder, 'mode': 'train',
                      'train_designs': ['realdesign1'], 'test_designs': ['realdesign1']}
            with self.assertRaises(ValueError):
                build_dataset(config)


if __name__ == '__main__':
    unittest.main()

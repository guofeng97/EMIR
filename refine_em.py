"""Fit the existing EM decoder on frozen graph representations."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from datasets.build_dataset import build_dataset
from models.build_model import build_model
from test import evaluate_model, build_metrics_report
from training_engine import set_global_seed, _full_rng_state

EM_PREFIX = 'em_stress_decoder.'


def cache_inputs(model, dataset, device):
    cached = []
    model.eval()
    for index, path in enumerate(dataset.files):
        graph = dataset.get_full_graph(index).to(device)
        inputs = []
        hook = model.em_stress_decoder.register_forward_pre_hook(
            lambda module, args: inputs.append(args[0].detach().cpu()))
        try:
            with torch.no_grad():
                model(graph)
        finally:
            hook.remove()
        physical = graph.kcl_edge_mask.detach().cpu().bool()
        cached.append(dict(inputs=torch.cat(inputs)[physical],
                           targets=graph.edge_y.detach().cpu()[physical]))
        print('Cached representations:', Path(path).stem, flush=True)
    return cached


def evaluate(model, config, device, output):
    inference = build_model(config).to(device)
    inference.load_state_dict(model.state_dict())
    metrics = build_metrics_report(evaluate_model(inference,
        build_dataset({**config, 'mode': 'test', 'spatial_root_nodes': 0}), device,
        use_physical_edge_labels=True, config=config), config)
    Path(output).write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics


def refine_em(checkpoint, config, device, output):
    settings = config['training_pipeline']['em_refine']
    set_global_seed(settings['seed'])
    torch.set_float32_matmul_precision(config.get('matmul_precision', 'highest'))
    model = build_model(config).to(device)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    source = payload['state_dict']
    model.load_state_dict(source)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(EM_PREFIX))
    data = build_dataset({**config, 'mode': 'train', 'spatial_root_nodes': 0,
                          'load_augmentation_range': None}).dataset
    cached = cache_inputs(model, data, device)
    specification = settings['final']
    destination = Path(output) / 'final'
    destination.mkdir(parents=True, exist_ok=False)
    model.em_stress_decoder.float()
    model.load_state_dict(source)
    dtype = torch.float64 if specification['precision'] == 'float64' else torch.float32
    model.em_stress_decoder.to(dtype=dtype)
    points = settings['points_per_design']
    rng = np.random.default_rng(settings['seed'])
    final_optimizer = None
    with (destination / 'training.jsonl').open('x') as log:
        for cycle in range(1, specification['cycles'] + 1):
            indices = []
            for row in cached:
                indices.append(torch.from_numpy(rng.integers(len(row['inputs']), size=points)))
            inputs = torch.cat([row['inputs'][index] for row, index in zip(cached, indices)]).to(device, dtype=dtype)
            target = torch.cat([row['targets'][index] for row, index in zip(cached, indices)]).to(device, dtype=dtype)
            target = target * config['em_target_scale']
            steps = specification['iterations']
            search = specification['line_search']
            options = dict(lr=specification['lr'], history_size=40, line_search_fn=search,
                max_iter=steps if search else 1, tolerance_grad=1e-7 if search else 1e-9,
                tolerance_change=1e-10 if search else 1e-12)
            if search:
                options['max_eval'] = 2 * steps
            optimizer = torch.optim.LBFGS(model.em_stress_decoder.parameters(), **options)
            def objective():
                residual = (model.em_stress_decoder(inputs) - target).reshape(len(cached), points, 5)
                per_design = residual.square().mean((1, 2)) + 2 * residual.mean(-1).square().mean(1)
                return (per_design + 1e-12).sqrt().mean()
            def closure():
                optimizer.zero_grad(set_to_none=True)
                loss = objective()
                loss.backward()
                return loss
            for step in range(1, 2 if search else steps + 1):
                loss = optimizer.step(closure)
                if step == specification.get('lr_decay_after'):
                    optimizer.param_groups[0]['lr'] = specification['decayed_lr']
                row = dict(cycle=cycle, step=step, objective=float(loss.detach()), lr=optimizer.param_groups[0]['lr'])
                log.write(json.dumps(row) + '\n')
            final_optimizer = optimizer.state_dict()
            del inputs, target
    assert all(torch.equal(value.cpu(), model.state_dict()[key].cpu())
               for key, value in source.items() if not key.startswith(EM_PREFIX))
    state = dict(state_dict=model.state_dict(), optimizer=final_optimizer, args=copy.deepcopy(config),
                 rng_state=_full_rng_state(), sampling_rng=rng.bit_generator.state,
                 iteration=specification['iterations'], cycle=specification['cycles'])
    torch.save(state, destination / 'training_state.pth')
    torch.save({'state_dict': model.state_dict()}, destination / 'model.pth')
    (destination / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    evaluate(model, config, device, destination / 'metrics.json')

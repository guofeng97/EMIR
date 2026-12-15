"""Prepare graph inputs and fit load-moment RMS on training designs only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import numpy as np
import torch

from data.currents import with_independent_currents, orient_by_independent_current
from data.features import append_load_moments, validate_graph, NODE_FEATURES
from data.preprocessing import build_graph_from_raw_design, design_paths


def build_graph(design, raw_dir):
    graph = build_graph_from_raw_design(design, raw_dir)
    graph, _ = with_independent_currents(graph, design_paths(raw_dir, design)['sp'])
    graph, _ = orient_by_independent_current(graph)
    del graph['node_names']
    return append_load_moments(graph)


def prepare_one(job):
    design, raw_dir, output = job
    torch.set_num_threads(1)
    graph = build_graph(design, raw_dir)
    validate_graph(graph)
    torch.save({'graph': graph}, Path(output) / (design + '.pt'))
    return design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', default='data/raw')
    parser.add_argument('--output-dir', default='data/processed')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--scaler', help='Use an existing training-input scaler for additional designs')
    args = parser.parse_args()
    root, output = Path(args.raw_dir), Path(args.output_dir)
    if args.workers < 1:
        parser.error('workers must be positive')
    if (output / 'manifest.json').exists() and not args.overwrite:
        print('Prepared data already exists. Use --overwrite to rebuild it.')
        return
    if any(output.glob('*.pt')) and not args.overwrite:
        raise FileExistsError('Choose a new output directory or explicitly pass --overwrite')
    files = list(root.glob('*.sp')) + list(root.glob('*/*.sp'))
    names = sorted({p.stem for p in files})
    if not names:
        raise FileNotFoundError('No design netlists found')
    temporary = output / '_unscaled'
    temporary.mkdir(parents=True, exist_ok=False)
    jobs = [(name, str(root), str(temporary)) for name in names]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(prepare_one, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            print(f'{number}/{len(names)}: {future.result()}', flush=True)
    if args.scaler:
        scaler = json.loads(Path(args.scaler).read_text())
        if scaler['labels_used'] or scaler['test_designs_used']:
            raise ValueError('Input scaling must be fitted on training inputs only')
    else:
        real_ids = {1, 2, 3, 4, 5, 6, 11, 12, 17, 18}
        training = [name for name in names if name.startswith('fakedesign') or
                    name.startswith('realdesign') and int(name.removeprefix('realdesign')) in real_ids]
        if len(training) != 110:
            raise ValueError('Fitting requires fake100 and training-real10; use --scaler for other inputs')
        squares = []
        for name in training:
            graph = torch.load(temporary / (name + '.pt'), weights_only=False)['graph']
            squares.append(graph.x[:, 10:].double().square().mean(0).numpy())
        rms = np.sqrt(np.mean(squares, axis=0))
        if not np.isfinite(rms).all() or not (rms > 0).all():
            raise ValueError('Invalid training-input RMS')
        scaler = dict(training_designs=training, labels_used=False, test_designs_used=False,
                      mean_subtracted=False, RMS=rms.tolist(), multiplier=(1 / rms).tolist())
    for name in names:
        graph = torch.load(temporary / (name + '.pt'), weights_only=False)['graph']
        graph.x[:, 10:] /= torch.as_tensor(scaler['RMS'], dtype=graph.x.dtype)
        metadata = json.loads(graph.moment_metadata)
        metadata.update(normalization='train-only equal-design RMS', fixed_input_multiplier=scaler['multiplier'])
        graph.moment_metadata = json.dumps(metadata)
        validate_graph(graph)
        torch.save({'graph': graph}, output / (name + '.pt'))
    (output / 'input_scaler.json').write_text(json.dumps(scaler, indent=2) + '\n')
    (output / 'manifest.json').write_text(json.dumps(dict(graph_count=len(names),
        node_feature_names=NODE_FEATURES, moment_horizons=[224, 3104],
        input_scaler='input_scaler.json', labels_used_for_features=False), indent=2) + '\n')
    shutil.rmtree(temporary)
    print(f'Prepared {len(names)} graphs in {output}')


if __name__ == '__main__':
    main()

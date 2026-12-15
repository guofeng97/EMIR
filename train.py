"""Pretrain on fake designs, fine-tune on real designs, then refine EM."""
import argparse
import copy
import json
from pathlib import Path
import torch

from training_engine import train_stage
from refine_em import refine_em
from utils.logger import create_run_directory
from datasets.gemir_dataset import _parse_design_names, _matches_design_selection


def load_state_dict(path):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    return payload.get('state_dict', payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--output-dir')
    parser.add_argument('--stage', choices=['pretrain', 'finetune', 'refine'])
    parser.add_argument('--checkpoint', help='Initialization for a selected stage')
    parser.add_argument('--resume', help='Continue a full-state checkpoint within the selected AdamW stage')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.resume and args.stage not in {'pretrain', 'finetune'}:
        parser.error('--resume requires --stage pretrain or finetune')
    if args.stage in {'finetune', 'refine'} and not (args.checkpoint or args.resume):
        parser.error('The selected stage requires --checkpoint or --resume')
    files = list(Path(config['processed_dir']).glob('*design*.pt'))
    stages = ['pretrain', 'finetune'] if args.stage is None else [args.stage]
    for stage in stages:
        selected = (config['training_pipeline'][stage]['train_designs'] if stage != 'refine'
                    else config['train_designs'])
        names = _parse_design_names(selected)
        if not any(_matches_design_selection(path.stem, names) for path in files):
            parser.error(f'Training data for {stage} is missing. Restore the fake and real training designs first.')
    if args.output_dir:
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = create_run_directory('runs/train')
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    torch.set_num_threads(1)
    device = torch.device('cpu' if args.cpu else f'cuda:{args.gpu}')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(.75, device)
    checkpoint = args.checkpoint
    for name in ['pretrain', 'finetune']:
        if args.stage and args.stage != name:
            continue
        settings = copy.deepcopy(config)
        settings.update(config['training_pipeline'][name])
        settings.update(logdir=str(output / name), resume_checkpoint=args.resume or checkpoint,
                        continue_training=bool(args.resume), stage_mode='joint')
        checkpoint = train_stage(settings, gpu=str(args.gpu), cpu=args.cpu)
        if args.cpu:
            continue
        torch.cuda.empty_cache()
    if args.stage in {None, 'refine'}:
        refine_em(checkpoint, config, device, output)
    print('Training outputs:', output, flush=True)


if __name__ == '__main__':
    main()

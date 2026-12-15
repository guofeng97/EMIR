"""Graph loading with explicit training and evaluation selections."""
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from data.features import validate_graph
from data.load_augmentation import LoadExcitationAugmentation
from utils.iccad_grid import load_ir_grid


def _design_sort_key(path):
    stem = Path(path).stem
    return (0 if stem.startswith('fake') else 1, int(''.join(c for c in stem if c.isdigit())))


def _parse_design_names(value):
    if value is None:
        return None
    names = value.replace(',', ' ').split() if isinstance(value, str) else value
    return {str(name).strip() for name in names if str(name).strip()} or None


def _matches_design_selection(stem, selected):
    for token in selected or []:
        if token == stem or token in {'fake', 'real'} and stem.startswith(token):
            return True
        if '-' in token:
            prefix, stop = token.rsplit('-', 1)
            digits = ''.join(c for c in prefix if c.isdigit())
            base = prefix[:-len(digits)] if digits else prefix
            suffix = stem[len(base):] if stem.startswith(base) else ''
            if digits and stop.isdigit() and suffix.isdigit() and int(digits) <= int(suffix) <= int(stop):
                return True
    return False


class GEMIRDataset(Dataset):
    def __init__(self, config):
        self.mode = config.get('mode', 'train')
        self.raw_dir = config.get('data_dir', 'data/raw')
        self.processed_dir = config.get('processed_dir', 'data/processed')
        files = sorted(Path(self.processed_dir).glob('*design*.pt'), key=_design_sort_key)
        train, test = (_parse_design_names(config.get(key)) for key in ('train_designs', 'test_designs'))
        if any(_matches_design_selection(p.stem, train) and _matches_design_selection(p.stem, test) for p in files):
            raise ValueError('Training and evaluation selections overlap')
        selection = _parse_design_names(config.get(self.mode + '_designs'))
        self.files = [str(p) for p in files if _matches_design_selection(p.stem, selection)]
        if not self.files:
            raise FileNotFoundError('No selected graphs; run prepare_data.py or check the dataset split')
        self.spatial_root_nodes = int(config.get('spatial_root_nodes', 0)) if self.mode == 'train' else 0
        self.spatial_context_hops = int(config.get('spatial_context_hops', 5))
        self.sampling_enabled = int(config.get('spatial_sampling_start_iter', 0)) == 0
        self._sampler_cache = {}
        self._ir_grid_cache = {}
        self.attach_ir_grid_target = bool(config.get('attach_ir_grid_target', False))
        interval = config.get('load_augmentation_range') if self.mode == 'train' else None
        self.load_augmentation = LoadExcitationAugmentation(interval) if interval is not None else None

    def __len__(self):
        return len(self.files)

    def get_full_graph(self, index):
        if index in self._sampler_cache:
            return self._sampler_cache[index].graph
        payload = torch.load(self.files[index], map_location='cpu', weights_only=False)
        graph = payload['graph']
        validate_graph(graph)
        if self.spatial_root_nodes:
            from datasets.spatial_sampling import SpatialContextSampler
            self._sampler_cache[index] = SpatialContextSampler(graph, self.spatial_root_nodes, self.spatial_context_hops)
        if self.attach_ir_grid_target:
            name = graph.design_name
            if name not in self._ir_grid_cache:
                self._ir_grid_cache[name] = load_ir_grid(self.raw_dir, name).float()
            grid = self._ir_grid_cache[name]
            graph.ir_grid_target = grid.reshape(-1)
            graph.ir_grid_shape = torch.tensor(grid.shape, dtype=torch.long)
        return graph

    def __getitem__(self, index):
        graph = self.get_full_graph(index)
        if self.spatial_root_nodes and self.sampling_enabled:
            graph = self._sampler_cache[index].sample()
        return self.load_augmentation(graph) if self.load_augmentation else graph


class GEMIRDataLoader:
    def __init__(self, dataset, config):
        self.dataset = dataset
        self.dataloader = DataLoader(dataset, batch_size=config.get('batch_size', 1),
            shuffle=dataset.mode == 'train', num_workers=config.get('num_workers', 0),
            pin_memory=torch.cuda.is_available())

    def __iter__(self):
        for graph in self.dataloader:
            yield graph, (graph.y, graph.edge_y), None

    def __len__(self):
        return len(self.dataloader)


def build_gemir_dataset(config):
    return GEMIRDataLoader(GEMIRDataset(config), config)

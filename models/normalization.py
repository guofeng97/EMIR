"""Unit-aware graph input normalization."""
import torch
from torch import nn


def graph_max(values, batch, eps):
    count = int(batch.max().item()) + 1 if batch.numel() else 1
    result = []
    for graph_id in range(count):
        selected = values[batch == graph_id]
        result.append(values.new_ones((values.size(-1),)) if selected.numel() == 0
                      else selected.abs().amax(dim=0).clamp_min(eps))
    return torch.stack(result)


def signed_log(values):
    return values.sign() * torch.log1p(values.abs())


class FeatureNormalizer(nn.Module):
    def __init__(self, eps=1e-12):
        super().__init__()
        self.eps = eps

    def forward(self, nodes, edges, attributes, batch=None):
        nodes, attributes = nodes.float(), attributes.float()
        if batch is None:
            batch = nodes.new_zeros(nodes.size(0), dtype=torch.long)
        normalized_nodes = self.normalize_nodes(nodes, batch, edges, attributes)
        normalized_edges = self.normalize_edges(nodes, edges, attributes, batch)
        return normalized_nodes, normalized_edges, attributes[:, 4].clamp(-1., 1.)

    def normalize_nodes(self, nodes, batch, edge_index, edge_attr):
        layer_scale = graph_max(nodes[:, 1:2], batch, self.eps)
        electrical = nodes[:, 6:9].clamp_min(0.)
        count = int(batch.max().item()) + 1
        sizes = torch.bincount(batch, minlength=count).to(nodes.dtype)
        load = nodes.new_zeros(count)
        load.index_add_(0, batch, nodes[:, 0].abs())
        reference = load / sizes.sqrt().clamp_min(1.)
        supplies = torch.bincount(batch[nodes[:, 6] == 0.], minlength=count).to(nodes.dtype)
        reference = reference / supplies.sqrt().clamp_min(1.)
        electrical = electrical * reference[batch, None] * 1000.
        encoded = torch.log1p(electrical)
        area = edge_attr[:, 2] * edge_attr[:, 3]
        node_area = nodes.new_zeros(nodes.size(0))
        node_area.index_add_(0, edge_index[0], area)
        node_area.index_add_(0, edge_index[1], area)
        total_area = nodes.new_zeros(count)
        total_area.index_add_(0, batch, node_area)
        weighted = nodes.new_zeros(count, 3)
        weighted.index_add_(0, batch, electrical * node_area[:, None])
        mean = weighted / total_area[:, None].clamp_min(self.eps)
        encoded = torch.cat([encoded[:, :1], signed_log(electrical[:, 1:] - mean[batch, 1:])], dim=1)
        return torch.cat([signed_log(nodes[:, :1] * 1e6), nodes[:, 1:2] / layer_scale[batch],
                          nodes[:, 2:6], encoded, nodes[:, 9:10] / 4., nodes[:, 10:]], dim=-1)

    def normalize_edges(self, nodes, edge_index, attributes, batch):
        edge_batch = batch[edge_index[1]]
        length_scale = graph_max(attributes[:, 2:3], edge_batch, self.eps)
        return torch.cat([torch.log1p(attributes[:, :1].clamp_min(0.)),
                          signed_log(attributes[:, 1:2] * 1e6),
                          attributes[:, 2:3] / length_scale[edge_batch].clamp_min(self.eps),
                          torch.log1p(attributes[:, 3:4].clamp_min(0.)), attributes[:, 4:5]], dim=-1)

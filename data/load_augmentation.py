"""Training-only, positive log-uniform load-amplitude augmentation."""
import math
import torch
from data.features import validate_graph


def signed_log_rescale(encoded, alpha):
    physical = encoded.sign() * torch.expm1(encoded.abs())
    return physical.sign() * torch.log1p(physical.abs() * alpha)


def augment_load_excitation(graph, alpha):
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Load amplitude must be positive and finite')
    validate_graph(graph)
    result = graph.clone()
    if alpha == 1.:
        return result
    result.x[:, 0] *= alpha
    for name in ('node_current', 'edge_current', 'y', 'edge_y', 'ir_grid_target'):
        if name in result:
            result[name] = result[name] * alpha
    for name in ('edge_attr', 'edge_attr_raw'):
        if name in result:
            result[name][:, 1] *= alpha
    result.x[:, 10:] *= alpha
    if 'normalized_node_features' in result:
        normalized = result.normalized_node_features
        normalized[:, 0] = signed_log_rescale(normalized[:, 0], alpha)
        normalized[:, 6:9] = signed_log_rescale(normalized[:, 6:9], alpha)
        normalized[:, 10:] = result.x[:, 10:]
    if 'normalized_edge_features' in result:
        result.normalized_edge_features[:, 1] = signed_log_rescale(result.normalized_edge_features[:, 1], alpha)
    return result


class LoadExcitationAugmentation:
    def __init__(self, interval):
        low, high = map(float, interval)
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
            raise ValueError('Expected positive ordered load-amplitude bounds')
        self.interval = low, high

    def __call__(self, graph):
        low, high = self.interval
        alpha = low if low == high else math.exp(float(torch.empty(()).uniform_(math.log(low), math.log(high))))
        return augment_load_excitation(graph, alpha)

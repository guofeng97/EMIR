"""Spatial training tiles with exact local message-passing context."""

import math

import numpy as np
import torch
from scipy.sparse import csr_matrix

from models.normalization import FeatureNormalizer
from data.features import validate_graph


class SpatialContextSampler:
    def __init__(self, graph, root_nodes, hops=5, normalization_mode="physics_supply_centered"):
        validate_graph(graph)
        self.graph = graph
        self.hops = int(hops)
        physical = graph.kcl_edge_mask.bool()
        edges = graph.edge_index[:, physical].numpy()
        self.adjacency = csr_matrix(
            (np.ones(edges.shape[1] * 2, dtype=np.int8),
             (np.r_[edges[0], edges[1]], np.r_[edges[1], edges[0]])),
            shape=(graph.num_nodes, graph.num_nodes),
        )
        bins = max(1, math.ceil(math.sqrt(graph.num_nodes / float(root_nodes))))
        xy = graph.pos.numpy().astype(np.float64)
        span = np.maximum(np.ptp(xy, axis=0), 1e-12)
        tile_xy = np.minimum(((xy - xy.min(axis=0)) / span * bins).astype(np.int64), bins - 1)
        self.tile_ids = tile_xy[:, 0] * bins + tile_xy[:, 1]
        self.tiles = np.unique(self.tile_ids)
        # Compute graph-wide normalization before sampling. This avoids
        # changing layer/length scales when a tile omits distant nodes.
        adapter = FeatureNormalizer()
        with torch.no_grad():
            nodes, edge, _ = adapter(graph.x, graph.edge_index, graph.edge_attr_raw)
        graph.normalized_node_features = nodes
        graph.normalized_edge_features = edge
        graph.naa_distance_reference = edge[:, 2].abs().median().clamp_min(1e-12).reshape(1)
        layer = graph.x[:, 1]
        wire = physical & (layer[graph.edge_index[0]] == layer[graph.edge_index[1]])
        graph.pde_reference_length = graph.edge_length[wire].median().reshape(1)

    def sample(self):
        tile = self.tiles[int(torch.randint(len(self.tiles), (1,)).item())]
        roots = self.tile_ids == tile
        selected = roots.copy()
        frontier = np.flatnonzero(selected)
        for _ in range(self.hops):
            neighbors = self.adjacency[frontier].indices
            frontier = np.unique(neighbors[~selected[neighbors]])
            if not frontier.size:
                break
            selected[frontier] = True
        nodes = np.flatnonzero(selected)
        graph = self.graph.subgraph(torch.from_numpy(nodes))
        graph.node_loss_mask = torch.from_numpy(roots[nodes])
        row, col = graph.edge_index
        graph.edge_label_mask = graph.kcl_edge_mask & (
            graph.node_loss_mask[row] | graph.node_loss_mask[col])
        return graph

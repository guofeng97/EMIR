"""Electrical distances and finite-horizon load moments."""
import json
import numpy as np
import torch
from scipy.sparse import csr_matrix,diags
from scipy.sparse.csgraph import dijkstra

BASE_NODE_FEATURES = ['injected_current_A', 'metal_layer', 'x_sin', 'x_cos', 'y_sin', 'y_cos', 'supply_resistance_1', 'supply_resistance_2', 'supply_resistance_3', 'node_degree']
MOMENT_HORIZONS = (224,3104)
MOMENT_FEATURES = ["load_moment_224", "load_moment_3104"]
NODE_FEATURES = BASE_NODE_FEATURES + MOMENT_FEATURES
EDGE_FEATURES = ["R_resistance_ohm", "I_E_current_A", "L_length", "W_width", "C_E_direction"]

def resistance_graph(num_nodes, edges, resistance):
    """Undirected shortest-path graph, using the cheapest parallel resistor."""
    src, dst = np.asarray(edges, dtype=np.int64)
    if not src.size:
        return csr_matrix((num_nodes, num_nodes), dtype=np.float64)
    # A shortest path uses the cheapest parallel resistor; CSR construction
    # would otherwise sum duplicate weights, which is not a path distance.
    low = np.minimum(src, dst)
    high = np.maximum(src, dst)
    order = np.lexsort((high, low))
    low, high, resistance = low[order], high[order], np.asarray(resistance)[order]
    starts = np.r_[0, np.flatnonzero((np.diff(low) != 0) | (np.diff(high) != 0)) + 1]
    src, dst = low[starts], high[starts]
    resistance = np.minimum.reduceat(resistance, starts)
    return csr_matrix(
        (np.r_[resistance, resistance], (np.r_[src, dst], np.r_[dst, src])),
        shape=(num_nodes, num_nodes),
    )

def nearest_supply_resistances(num_nodes, edges, resistance, supplies, k=3):
    """Shortest paths to the k closest distinct suppliers, bounded memory."""
    supplies = np.unique(np.asarray(supplies, dtype=np.int64))
    if not supplies.size:
        raise ValueError("Electrical PE requires netlist supply nodes")
    graph = resistance_graph(num_nodes, edges, resistance)
    best = np.full((k, num_nodes), np.inf)
    for start in range(0, len(supplies), 16):
        distances = dijkstra(graph, directed=False, indices=supplies[start:start + 16])
        candidates = np.concatenate([best, distances], axis=0)
        best = np.partition(candidates, k - 1, axis=0)[:k]
    best.sort(axis=0)
    # Disconnected components can have fewer than k reachable suppliers.
    # Repeat the furthest reachable supplier instead of using a global value.
    finite = np.isfinite(best)
    furthest = np.where(finite, best, 0.0).max(axis=0)
    disconnected = ~finite[0]
    if disconnected.any():
        finite_values = best[finite]
        if not finite_values.size:
            raise ValueError("No nodes are reachable from the supplied sources")
        furthest[disconnected] = finite_values.max()
    return np.where(finite, best, furthest[None]).T.astype(np.float32)

def load_moments(graph, power=.95, times=MOMENT_HORIZONS):
    """Return dimensionless moments and their input-derived amplitude scale.

    This is finite-step diffusion, not an iteration-free feature. No current
    reinjection, convergence criterion or voltage equation solve is performed.
    """
    def array(value):
        return value.detach().cpu().numpy()
    times = np.asarray(times, dtype=int)
    if times.ndim != 1 or not len(times) or np.any(times < 32) or np.any(np.diff(times) <= 0):
        raise ValueError('Times must increase strictly from at least32')
    n = int(graph.num_nodes)
    physical = array(graph.kcl_edge_mask).astype(bool).ravel()
    a, b = array(graph.edge_index)[:, physical]
    resistance = array(graph.edge_resistance).ravel()[physical].astype(float)
    load = array(graph.node_current).astype(float).ravel()
    interior = ~array(graph.source_node_mask).astype(bool).ravel()
    if (np.any(resistance <= 0) or np.any(load < 0) or not 0 < power < 1
            or not np.isfinite(resistance).all() or not np.isfinite(load).all()):
        raise ValueError('Invalid resistance, load or moment order')
    w = csr_matrix((1 / resistance, (a, b)), shape=(n, n))
    w = w + w.T
    d = w.dot(np.ones(n))
    d[d == 0] = 1
    q = (diags(1 / d[interior]) @ w[interior][:, interior]).tocsr()
    out = np.zeros((n, len(times)))
    if not interior.any():
        return out, 0.
    scale = load[interior].sum() / d[interior].sum()
    if scale == 0:
        return out, scale
    z = load[interior] / (scale * d[interior])
    for _ in range(32):
        z = .5 * (z + q @ z)
    z = z ** power
    step = 32
    for column, horizon in enumerate(times):
        while step < horizon:
            z = q @ z
            step += 1
        out[interior, column] = z ** (1 / power)
    return out, scale


def append_load_moments(graph, rms=None):
    """Append two input-only moments, with optional fixed training RMS scaling."""
    moments, scale = load_moments(graph)
    values = (moments * (1e4 * scale)).astype(np.float32)
    graph.x = torch.cat([graph.x[:, :10], torch.from_numpy(values)], dim=1)
    if rms is not None:
        graph.x[:, 10:] /= torch.as_tensor(rms, dtype=graph.x.dtype)
    graph.node_current = graph.x[:, :1]
    graph.node_feature_names = list(NODE_FEATURES)
    graph.node_feature_mode = 'network'
    graph.centrality_method = 'finite_horizon_load_moments'
    graph.centrality_iterations = max(MOMENT_HORIZONS)
    graph.moment_metadata = json.dumps(dict(horizons=list(MOMENT_HORIZONS), lazy_steps=32,
        power=.95, amplitude='10000*s*C_h', scale=scale, labels_used=False,
        voltage_solve=False, edge_current_used=False, iterative_diffusion=True))
    return graph


def validate_graph(graph):
    """Reject reordered inputs, decoder contexts or invalid physical values."""
    if (graph.x.ndim != 2 or graph.x.shape[1] != 12
            or graph.edge_attr_raw.shape != (graph.edge_index.shape[1], 5)
            or list(graph.node_feature_names) != NODE_FEATURES
            or graph.node_feature_mode != 'network'
            or any(key in graph for key in ('node_decoder_context', 'edge_decoder_context', 'node_voltage'))):
        raise ValueError('Expected twelve node inputs, five edge inputs and embedding-only decoders')
    for key in ('x', 'edge_attr_raw', 'y', 'edge_y', 'pos'):
        if not torch.isfinite(graph[key]).all():
            raise ValueError(f'Nonfinite graph field: {key}')
    metadata = json.loads(graph.moment_metadata)
    if (metadata['horizons'] != list(MOMENT_HORIZONS) or metadata['power'] != .95
            or metadata['labels_used'] or metadata['voltage_solve'] or metadata['edge_current_used']):
        raise ValueError('Unexpected load-moment definition')

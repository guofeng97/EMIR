from __future__ import annotations

import math

from typing import Optional

import torch

import torch.nn as nn

import torch.nn.functional as F

from torch import Tensor

from torch.utils.checkpoint import checkpoint as gradient_checkpoint

from torch_geometric.utils import softmax

def scatter_mean(src: Tensor, index: Tensor, dim_size: int) -> Tensor:
    out = src.new_zeros((dim_size, src.size(-1)))
    out.index_add_(0, index, src)
    count = src.new_zeros((dim_size, 1))
    count.index_add_(0, index, torch.ones((src.size(0), 1), device=src.device, dtype=src.dtype))
    return out / count.clamp_min(1.0)

def ensure_batch(x: Tensor, batch: Optional[Tensor]) -> Tensor:
    if batch is None:
        return x.new_zeros(x.size(0), dtype=torch.long)
    return batch

def graph_feature_max(values: Tensor, batch: Tensor, eps: float = 1.0e-12) -> Tensor:
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
    result = []
    for graph_id in range(num_graphs):
        graph_values = values[batch == graph_id]
        if graph_values.numel() == 0:
            result.append(values.new_ones((values.size(-1),)))
        else:
            max_values = graph_values.abs().amax(dim=0).clamp_min(eps)
            result.append(max_values)
    return torch.stack(result, dim=0)

def signed_log1p(values: Tensor) -> Tensor:
    return torch.sign(values) * torch.log1p(values.abs())

def build_edge_neighbor_index(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Build line-graph style edge neighborhoods from incident PG wires.

    Returns a [2, P] tensor where row 0 is the target/current edge q and
    row 1 is a candidate neighboring edge k sharing one endpoint with q.
    The query edge itself and its reverse duplicate are excluded; candidates
    contain incident edges sharing either endpoint.
    """
    num_edges = edge_index.size(1)
    if num_edges == 0:
        return edge_index.new_empty((2, 0))

    device = edge_index.device
    incident_nodes = torch.cat([edge_index[0], edge_index[1]], dim=0)
    incident_edges = torch.arange(num_edges, device=device).repeat(2)
    order = torch.argsort(incident_nodes)
    sorted_nodes = incident_nodes[order]
    sorted_edges = incident_edges[order]

    counts_all = torch.bincount(sorted_nodes, minlength=num_nodes)
    nonzero_nodes = torch.nonzero(counts_all > 0, as_tuple=False).flatten()
    if nonzero_nodes.numel() == 0:
        return edge_index.new_empty((2, 0))

    starts_all = torch.cumsum(counts_all, dim=0) - counts_all
    target_chunks: list[Tensor] = []
    neighbor_chunks: list[Tensor] = []
    for degree in torch.unique(counts_all[nonzero_nodes]):
        degree_int = int(degree.item())
        if degree_int <= 0:
            continue
        nodes = nonzero_nodes[counts_all[nonzero_nodes] == degree_int]
        starts = starts_all[nodes].long()
        positions = starts[:, None] + torch.arange(degree_int, device=device, dtype=torch.long).view(1, -1)
        group_edges = sorted_edges[positions]
        target_chunks.append(group_edges.repeat_interleave(degree_int, dim=1).reshape(-1))
        neighbor_chunks.append(group_edges.repeat(1, degree_int).reshape(-1))

    if not target_chunks:
        return edge_index.new_empty((2, 0))
    target = torch.cat(target_chunks, dim=0)
    neighbor = torch.cat(neighbor_chunks, dim=0)
    row, col = edge_index
    same_edge = target == neighbor
    reverse_duplicate = (row[target] == col[neighbor]) & (col[target] == row[neighbor])
    valid = ~(same_edge | reverse_duplicate)
    return torch.stack([target[valid], neighbor[valid]], dim=0)

class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        dropout: float = 0.0,
        activation: type[nn.Module] = nn.GELU,
        use_norm: bool = True,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(last_dim, hidden_dim))
            if use_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(activation())
            # Keep module indices stable across dropout probabilities so a
            # checkpoint can be evaluated with deterministic dropout=0.
            layers.append(nn.Dropout(dropout))
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

class NeighborDistanceAttentionConv(nn.Module):
    """Distance-aware, multi-head node aggregation."""

    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        heads: int = 4,
        beta: float = 1.0,
        distance_threshold: Optional[float] = None,
        max_distance_weight: float = 16.0,
        dropout: float = 0.0,
        chunk_size: int = 65536,
        negative_slope: float = 0.2,
        eps: float = 1.0e-12,
    ):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.beta = beta
        self.distance_threshold = distance_threshold
        self.max_distance_weight = max_distance_weight
        self.dropout = dropout
        self.chunk_size = max(int(chunk_size), 1)
        self.negative_slope = negative_slope
        self.eps = eps

        self.node_lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_lin = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.att = nn.Parameter(torch.empty(heads, 3 * self.head_dim))
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.node_lin.weight)
        nn.init.xavier_uniform_(self.edge_lin.weight)
        nn.init.xavier_uniform_(self.att)
        nn.init.xavier_uniform_(self.out_lin.weight)
        nn.init.zeros_(self.out_lin.bias)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        edge_direction: Optional[Tensor] = None,
        distance_attr: Optional[Tensor] = None,
        distance_reference: Optional[Tensor] = None,
    ) -> Tensor:
        if edge_attr.size(-1) != self.edge_dim:
            raise ValueError(f"edge_attr has {edge_attr.size(-1)} channels, expected {self.edge_dim}")
        if edge_direction is None:
            edge_direction = x.new_ones(edge_index.size(1))
        else:
            edge_direction = edge_direction.to(device=x.device, dtype=x.dtype)

        x_proj = self.node_lin(x).view(-1, self.heads, self.head_dim)
        edge_proj = self.edge_lin(edge_attr).view(-1, self.heads, self.head_dim)
        distance_weight = self._distance_weight(
            edge_attr if distance_attr is None else distance_attr, reference=distance_reference)

        source, target = edge_index
        score = self._attention_scores(x_proj, edge_proj, source, target, edge_direction)
        alpha = softmax(score, target, num_nodes=x.size(0))
        alpha = alpha * distance_weight.view(-1, 1)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        out = self._aggregate_messages(x_proj, edge_proj, source, target, alpha, x.size(0))
        return self.out_lin(out.reshape(-1, self.hidden_dim))

    def _attention_scores(
        self,
        x_proj: Tensor,
        edge_proj: Tensor,
        source: Tensor,
        target: Tensor,
        edge_direction: Tensor,
    ) -> Tensor:
        score = x_proj.new_empty((source.numel(), self.heads))
        for start in range(0, source.numel(), self.chunk_size):
            end = min(start + self.chunk_size, source.numel())
            src = source[start:end]
            dst = target[start:end]
            # GEMIR Eq. (3): a^T LeakyReLU([v_i || e_ij || v_j]) * d_ij.
            def score_chunk(nodes, edges, src_index, dst_index):
                joined = torch.cat([nodes[dst_index], edges, nodes[src_index]], dim=-1)
                joined = F.leaky_relu(joined, negative_slope=self.negative_slope)
                return (joined * self.att.unsqueeze(0)).sum(dim=-1)

            if self.training and torch.is_grad_enabled():
                chunk_score = gradient_checkpoint(
                    score_chunk, x_proj, edge_proj[start:end], src, dst, use_reentrant=False)
            else:
                chunk_score = score_chunk(x_proj, edge_proj[start:end], src, dst)
            score[start:end] = chunk_score * edge_direction[start:end].view(-1, 1)
        return score

    def _aggregate_messages(
        self,
        x_proj: Tensor,
        edge_proj: Tensor,
        source: Tensor,
        target: Tensor,
        alpha: Tensor,
        num_nodes: int,
    ) -> Tensor:
        out = x_proj.new_zeros((num_nodes, self.heads, self.head_dim))
        for start in range(0, source.numel(), self.chunk_size):
            end = min(start + self.chunk_size, source.numel())
            # GEMIR Eq. (4) aggregates the neighbouring node representation;
            # the edge representation affects alpha, but is not added to v_j.
            def message_chunk(values, indices, coefficients):
                return values[indices] * coefficients.unsqueeze(-1)

            if self.training and torch.is_grad_enabled():
                weighted = gradient_checkpoint(message_chunk, x_proj, source[start:end],
                                               alpha[start:end], use_reentrant=False)
            else:
                weighted = message_chunk(x_proj, source[start:end], alpha[start:end])
            out.index_add_(0, target[start:end], weighted)
        return out

    def _distance_weight(self, edge_attr: Tensor, reference: Optional[Tensor] = None) -> Tensor:
        if edge_attr.size(-1) >= 3:
            distance = edge_attr[:, 2].abs().clamp_min(self.eps)
        else:
            distance = torch.linalg.vector_norm(edge_attr, dim=-1).clamp_min(self.eps)
        if self.distance_threshold is None:
            threshold = (distance.detach().median() if reference is None else reference.reshape(-1)[0]).clamp_min(self.eps)
        else:
            threshold = edge_attr.new_tensor(self.distance_threshold)
        weight = (distance / threshold).clamp_min(self.eps).pow(-self.beta)
        return weight.clamp(max=self.max_distance_weight)

class PINN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: Optional[int] = None, num_layers: int = 5, dropout: float = 0.0):
        super().__init__()
        output_dim = input_dim if output_dim is None else output_dim
        hidden_dims = [hidden_dim] * max(num_layers - 1, 1)
        self.net = MLP(input_dim, hidden_dims, output_dim, dropout=dropout, activation=nn.LeakyReLU, use_norm=False)

    def forward(self, edge_embedding: Tensor) -> Tensor:
        return self.net(edge_embedding)

class EdgeAttentionAggregator(nn.Module):
    """GAT-style edge attention over endpoint nodes and incident edges."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        out_dim: int,
        heads: int = 4,
        dropout: float = 0.1,
        chunk_size: int = 65536,
        strict_architecture: bool = False,
    ):
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError("out_dim must be divisible by heads")
        self.out_dim = out_dim
        self.heads = heads
        self.head_dim = out_dim // heads
        self.scale = self.head_dim ** -0.5
        self.chunk_size = max(int(chunk_size), 1)
        self.strict_architecture = bool(strict_architecture)

        self.edge_residual = (
            nn.Identity() if self.strict_architecture
            else (nn.Linear(edge_dim, out_dim) if edge_dim != out_dim else nn.Identity())
        )
        self.edge_query = nn.Linear(edge_dim, out_dim, bias=False)
        self.edge_key = nn.Linear(edge_dim, out_dim, bias=False)
        self.edge_value = nn.Linear(edge_dim, out_dim, bias=False)
        self.node_key = nn.Linear(node_dim, out_dim, bias=False)
        self.node_value = nn.Linear(node_dim, out_dim, bias=False)
        self.node_type_bias = nn.Parameter(torch.zeros(heads))
        self.edge_type_bias = nn.Parameter(torch.zeros(heads))
        self.gat_att = nn.Parameter(torch.empty(heads, 2 * self.head_dim))
        self.out_lin = nn.Identity() if self.strict_architecture else nn.Linear(out_dim, out_dim)
        self.norm1 = nn.Identity() if self.strict_architecture else nn.LayerNorm(out_dim)
        self.norm2 = nn.Identity() if self.strict_architecture else nn.LayerNorm(out_dim)
        self.ffn = nn.Identity() if self.strict_architecture else MLP(out_dim, [out_dim * 2], out_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.gat_att)

    def forward(
        self,
        node_embedding: Tensor,
        edge_index: Tensor,
        edge_embedding: Tensor,
        edge_neighbor_index: Optional[Tensor] = None,
    ) -> Tensor:
        row, col = edge_index
        num_edges = edge_embedding.size(0)
        if edge_neighbor_index is None:
            edge_neighbor_index = build_edge_neighbor_index(edge_index, node_embedding.size(0))
        edge_neighbor_index = edge_neighbor_index.to(device=edge_embedding.device, dtype=torch.long)

        query = self.edge_query(edge_embedding).view(num_edges, self.heads, self.head_dim)
        edge_key = self.edge_key(edge_embedding).view(num_edges, self.heads, self.head_dim)
        edge_value = self.edge_value(edge_embedding).view(num_edges, self.heads, self.head_dim)
        node_key = self.node_key(node_embedding).view(node_embedding.size(0), self.heads, self.head_dim)
        node_value = self.node_value(node_embedding).view(node_embedding.size(0), self.heads, self.head_dim)

        endpoint_target = torch.arange(num_edges, device=edge_embedding.device).repeat(2)
        endpoint_nodes = torch.cat([row, col], dim=0)
        edge_target, edge_source = edge_neighbor_index

        node_scores = self._score_candidates(
            query,
            node_key,
            endpoint_target,
            endpoint_nodes,
            self.node_type_bias,
        )
        edge_scores = self._score_candidates(
            query,
            edge_key,
            edge_target,
            edge_source,
            self.edge_type_bias,
        )
        target_all = torch.cat([endpoint_target, edge_target], dim=0)
        score_all = torch.cat([node_scores, edge_scores], dim=0)
        alpha_all = softmax(score_all, target_all, num_nodes=num_edges)
        alpha_all = F.dropout(alpha_all, p=self.dropout.p, training=self.training)
        node_alpha = alpha_all[: endpoint_target.numel()]
        edge_alpha = alpha_all[endpoint_target.numel() :]

        del node_scores, edge_scores, score_all, target_all

        context = edge_embedding.new_zeros((num_edges, self.heads, self.head_dim))
        self._accumulate_candidates(context, node_value, endpoint_target, endpoint_nodes, node_alpha)
        self._accumulate_candidates(context, edge_value, edge_target, edge_source, edge_alpha)
        del alpha_all, node_alpha, edge_alpha, endpoint_target, endpoint_nodes, edge_target, edge_source

        updated_chunks = []
        for start in range(0, num_edges, self.chunk_size):
            end = min(start + self.chunk_size, num_edges)
            context_chunk = context[start:end].reshape(end - start, self.out_dim)
            attended = self.out_lin(context_chunk)
            residual = self.edge_residual(edge_embedding[start:end])
            if self.strict_architecture:
                # Eq. (5) uses a GAT EAA, not a Transformer residual block.
                updated = F.leaky_relu(context_chunk, negative_slope=0.2)
            else:
                updated = self.norm1(residual + self.dropout(F.elu(attended)))
                updated = self.norm2(updated + self.dropout(self.ffn(updated)))
            updated_chunks.append(updated)
        return torch.cat(updated_chunks, dim=0)

    def _score_candidates(
        self,
        query: Tensor,
        key: Tensor,
        target_index: Tensor,
        source_index: Tensor,
        type_bias: Tensor,
    ) -> Tensor:
        scores = query.new_empty((target_index.numel(), self.heads))
        for start in range(0, target_index.numel(), self.chunk_size):
            end = min(start + self.chunk_size, target_index.numel())
            def score_chunk(q_all, k_all, target, source, bias):
                q, k = q_all[target], k_all[source]
                if self.strict_architecture:
                    joined = torch.cat([q, k], dim=-1)
                    linear_score = (joined * self.gat_att.unsqueeze(0)).sum(dim=-1) + bias.view(1, -1)
                    return F.leaky_relu(linear_score, negative_slope=0.2)
                return (q * k).sum(dim=-1) * self.scale + bias.view(1, -1)

            if self.training and torch.is_grad_enabled():
                scores[start:end] = gradient_checkpoint(
                    score_chunk, query, key, target_index[start:end], source_index[start:end],
                    type_bias, use_reentrant=False)
            else:
                scores[start:end] = score_chunk(query, key, target_index[start:end], source_index[start:end], type_bias)
        return scores

    def _accumulate_candidates(
        self,
        out: Tensor,
        value: Tensor,
        target_index: Tensor,
        source_index: Tensor,
        alpha: Tensor,
    ) -> None:
        for start in range(0, target_index.numel(), self.chunk_size):
            end = min(start + self.chunk_size, target_index.numel())
            def message_chunk(values, indices, coefficients):
                return values[indices] * coefficients.unsqueeze(-1)

            if self.training and torch.is_grad_enabled():
                weighted = gradient_checkpoint(message_chunk, value, source_index[start:end],
                                               alpha[start:end], use_reentrant=False)
            else:
                weighted = message_chunk(value, source_index[start:end], alpha[start:end])
            out.index_add_(0, target_index[start:end], weighted)

class NodeEdgeAttentionLayer(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        heads: int = 4,
        dropout: float = 0.1,
        nda_beta: float = 1.0,
        nda_distance_threshold: Optional[float] = None,
        nda_chunk_size: int = 65536,
        eaa_chunk_size: int = 65536,
        strict_architecture: bool = False,
    ):
        super().__init__()
        self.strict_architecture = bool(strict_architecture)
        self.node_residual = (
            nn.Identity() if self.strict_architecture
            else (nn.Linear(node_dim, hidden_dim) if node_dim != hidden_dim else nn.Identity())
        )
        self.node_pre = nn.Linear(node_dim, hidden_dim) if node_dim != hidden_dim else nn.Identity()
        self.node_attention = NeighborDistanceAttentionConv(
            hidden_dim=hidden_dim,
            edge_dim=edge_dim,
            heads=heads,
            beta=nda_beta,
            distance_threshold=nda_distance_threshold,
            dropout=dropout,
            chunk_size=nda_chunk_size,
        )
        self.node_norm1 = nn.Identity() if self.strict_architecture else nn.LayerNorm(hidden_dim)
        self.node_norm2 = nn.Identity() if self.strict_architecture else nn.LayerNorm(hidden_dim)
        self.node_ffn = nn.Identity() if self.strict_architecture else MLP(hidden_dim, [hidden_dim * 4], hidden_dim, dropout=dropout)
        self.edge_update = EdgeAttentionAggregator(
            node_dim,
            edge_dim,
            hidden_dim,
            heads=heads,
            dropout=dropout,
            chunk_size=eaa_chunk_size,
            strict_architecture=strict_architecture,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_embedding: Tensor,
        edge_embedding: Tensor,
        edge_index: Tensor,
        edge_direction: Optional[Tensor] = None,
        distance_attr: Optional[Tensor] = None,
        edge_neighbor_index: Optional[Tensor] = None,
        distance_reference: Optional[Tensor] = None,
    ):
        # NAA_l and EAA_l are parallel updates from the same (v_l, e_l).
        # Their outputs cross only at the next layer: v_{l+1} enters EAA_{l+1}
        # and e_{l+1} enters NAA_{l+1}.
        previous_node = node_embedding
        previous_edge = edge_embedding
        node_input = self.node_pre(previous_node)
        node_message = self.node_attention(
            node_input,
            edge_index,
            previous_edge,
            edge_direction=edge_direction,
            distance_attr=distance_attr,
            distance_reference=distance_reference,
        )
        if self.strict_architecture:
            # Eq. (4) has no Transformer residual, LayerNorm, or FFN block.
            node_embedding = F.leaky_relu(node_message, negative_slope=0.2)
        else:
            node_embedding = self.node_norm1(self.node_residual(previous_node) + self.dropout(F.elu(node_message)))
            node_embedding = self.node_norm2(node_embedding + self.dropout(self.node_ffn(node_embedding)))
        edge_embedding = self.edge_update(
            previous_node,
            edge_index,
            previous_edge,
            edge_neighbor_index=edge_neighbor_index,
        )
        return node_embedding, edge_embedding


class GEMIR(nn.Module):
    """Coupled three-layer node/edge attention with parallel PINN embeddings."""
    def __init__(self, raw_node_feat_dim=12, raw_edge_feat_dim=5, node_emb_dim=64,
                 edge_emb_dim=64, hidden_dim=128, num_layers=3, heads=4,
                 node_output_dim=1, edge_output_dim=5, dropout=0., nda_beta=.02,
                 nda_distance_threshold=None, nda_chunk_size=8192, eaa_chunk_size=8192,
                 ir_decoder_use_norm=False, use_gradient_checkpointing=True,
                 edge_decode_chunk_size=4096):
        super().__init__()
        from models.normalization import FeatureNormalizer
        if raw_node_feat_dim != 12 or raw_edge_feat_dim != 5:
            raise ValueError('GEMIR requires twelve node inputs and five edge inputs')
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        self.edge_decode_chunk_size = int(edge_decode_chunk_size or 0)
        self.feature_adapter = FeatureNormalizer()
        self.node_encoder = nn.Linear(raw_node_feat_dim, node_emb_dim)
        self.edge_encoder = nn.Linear(raw_edge_feat_dim, edge_emb_dim)
        self.layers = nn.ModuleList()
        node_dim, edge_dim = node_emb_dim, edge_emb_dim
        for _ in range(num_layers):
            self.layers.append(NodeEdgeAttentionLayer(node_dim=node_dim, edge_dim=edge_dim,
                hidden_dim=hidden_dim, heads=heads, dropout=dropout, nda_beta=nda_beta,
                nda_distance_threshold=nda_distance_threshold, nda_chunk_size=nda_chunk_size,
                eaa_chunk_size=eaa_chunk_size, strict_architecture=True))
            node_dim = edge_dim = hidden_dim
        final_dim = hidden_dim * num_layers
        self.pinn = PINN(edge_emb_dim, hidden_dim=hidden_dim, output_dim=final_dim, dropout=dropout)
        self.ir_drop_decoder = MLP(final_dim, [hidden_dim // 2], node_output_dim,
                                   dropout=dropout, use_norm=ir_decoder_use_norm)
        self.em_stress_decoder = MLP(final_dim * 2, [hidden_dim // 2], edge_output_dim, dropout=dropout)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def parameter_task(self, name):
        if name.startswith(('node_encoder', 'ir_drop_decoder')):
            return 'node'
        if name.startswith(('edge_encoder', 'em_stress_decoder', 'pinn')):
            return 'edge'
        if any(key in name for key in ('.node_attention', '.node_residual', '.node_pre', '.node_norm', '.node_ffn')):
            return 'node'
        return 'edge' if '.edge_update' in name else 'shared'

    def _decode_edges(self, final, pinn_input):
        size = self.edge_decode_chunk_size
        if size <= 0 or final.size(0) <= size:
            return self.em_stress_decoder(torch.cat([final, self.pinn(pinn_input)], dim=-1))
        chunks = []
        for start in range(0, final.size(0), size):
            joined = torch.cat([final[start:start + size], self.pinn(pinn_input[start:start + size])], dim=-1)
            chunks.append(self.em_stress_decoder(joined))
        return torch.cat(chunks)

    def forward(self, data, output_task='both'):
        if output_task not in {'both', 'node', 'edge'}:
            raise ValueError('Unknown output task')
        if data.x.size(1) != 12 or any(key in data for key in ('node_decoder_context', 'edge_decoder_context')):
            raise ValueError('Expected node inputs with embedding-only decoders')
        nodes = data.x.float()
        edges = getattr(data, 'edge_attr_raw', data.edge_attr).float()
        if hasattr(data, 'normalized_node_features') and hasattr(data, 'normalized_edge_features'):
            nodes = data.normalized_node_features.float()
            edges = data.normalized_edge_features.float()
            direction = edges[:, 4]
        else:
            nodes, edges, direction = self.feature_adapter(nodes, data.edge_index, edges,
                                                          batch=getattr(data, 'batch', None))
        nodes, edge_embedding = self.node_encoder(nodes), self.edge_encoder(edges)
        pinn_input = edge_embedding
        neighbors = getattr(data, 'edge_neighbor_index', None)
        if neighbors is not None and neighbors.numel() and int(neighbors.max()) >= data.edge_index.size(1):
            neighbors = None
        if neighbors is None:
            neighbors = build_edge_neighbor_index(data.edge_index, nodes.size(0))
        node_history, edge_history = [], []
        for layer in self.layers:
            def apply_layer(node_input, edge_input, current=layer):
                return current(node_input, edge_input, data.edge_index, edge_direction=direction,
                               distance_attr=edges, distance_reference=getattr(data, 'naa_distance_reference', None),
                               edge_neighbor_index=neighbors)
            if self.use_gradient_checkpointing and self.training:
                nodes, edge_embedding = gradient_checkpoint(apply_layer, nodes, edge_embedding, use_reentrant=False)
            else:
                nodes, edge_embedding = apply_layer(nodes, edge_embedding)
            if output_task in {'both', 'node'}:
                node_history.append(nodes)
            if output_task in {'both', 'edge'}:
                edge_history.append(edge_embedding)
        ir = self.ir_drop_decoder(torch.cat(node_history, dim=-1)) if node_history else None
        em = self._decode_edges(torch.cat(edge_history, dim=-1), pinn_input) if edge_history else None
        return ir, em

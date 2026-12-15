import torch
import torch.nn as nn

from utils.em_transforms import decode_em_prediction, encode_em_target
from utils.ir_transforms import decode_ir_prediction, encode_ir_target
from utils.iccad_grid import prediction_to_ir_grid


def _metal_layer_values(data):
    """Locate the metal-layer feature in compact and standard layouts."""
    names = getattr(data, "node_feature_names", None)
    if isinstance(names, (list, tuple)) and len(names) == 1 and isinstance(names[0], (list, tuple)):
        names = names[0]
    if isinstance(names, (list, tuple)):
        for index, name in enumerate(names):
            if str(name).startswith("C_M_") or str(name) in {"C_M", "metal_layer"}:
                return data.x[:, index]
    if data.x.size(-1) in {9, 11}:
        return data.x[:, 1]
    if data.x.size(-1) >= 3:
        return data.x[:, 2]
    raise ValueError("Could not locate metal-layer feature C_M")


class KCLLoss(nn.Module):
    """
    Kirchhoff current residual from predicted IR drop. IR drop is a voltage loss,
    so endpoint voltage differences are the negative of drop differences up to
    a constant VDD term.
    """

    def __init__(self, use_node_current=False, reduction="sum"):
        super().__init__()
        self.use_node_current = use_node_current
        if reduction not in {"sum", "mean"}:
            raise ValueError("KCL reduction must be 'sum' or 'mean'.")
        self.reduction = reduction

    def forward(self, ir_drop_pred, edge_index, edge_resistance, node_current=None, edge_mask=None, node_mask=None):
        if edge_mask is not None:
            edge_index = edge_index[:, edge_mask]
            edge_resistance = edge_resistance[edge_mask]

        row, col = edge_index
        ir_drop = ir_drop_pred.view(-1)
        resistance = edge_resistance.view(-1).clamp_min(1e-12)

        edge_current = (ir_drop[col] - ir_drop[row]) / resistance
        residual = ir_drop.new_zeros(ir_drop.size(0))
        residual.index_add_(0, row, edge_current)
        residual.index_add_(0, col, -edge_current)

        if self.use_node_current and node_current is not None:
            residual = residual + node_current.view(-1).to(residual.device, residual.dtype)

        squared = residual.pow(2)
        if node_mask is not None:
            squared = squared[node_mask.bool()]
        return squared.sum() if self.reduction == "sum" else squared.mean()


class KorhonenPDELoss(nn.Module):
    """
    Steady-state Korhonen PDE residual using five stress samples per edge.
    """

    def __init__(self, normalize_dx=False, use_boundary=True, reduction="sum"):
        super().__init__()
        self.normalize_dx = normalize_dx
        self.use_boundary = use_boundary
        if reduction not in {"sum", "mean"}:
            raise ValueError("PDE reduction must be 'sum' or 'mean'.")
        self.reduction = reduction

    def forward(self, em_stress_pred, edge_length, edge_index=None, boundary_pairs=None, reference_length=None):
        if em_stress_pred.size(-1) != 5:
            raise ValueError("EM stress prediction must have shape [num_edges, 5].")

        length = edge_length.view(-1).to(em_stress_pred.device, em_stress_pred.dtype).clamp_min(1e-12)
        if self.normalize_dx:
            reference = length.detach().median() if reference_length is None else reference_length.reshape(-1)[0]
            length = length / reference.clamp_min(1e-12)
        dx = (length / 4.0).view(-1, 1).clamp_min(1e-6)

        second = (em_stress_pred[:, 2:] - 2.0 * em_stress_pred[:, 1:-1] + em_stress_pred[:, :-2]) / dx.pow(2)
        residuals = [second.reshape(-1)]

        if self.use_boundary and edge_index is not None:
            if boundary_pairs is None:
                boundary = self._boundary_second_derivatives(em_stress_pred, edge_index, dx.view(-1))
            else:
                boundary = self._paired_boundary_second_derivatives(
                    em_stress_pred, dx.view(-1), boundary_pairs
                )
            if boundary.numel() > 0:
                residuals.append(boundary)

        squared = torch.cat(residuals).pow(2)
        return squared.sum() if self.reduction == "sum" else squared.mean()

    @staticmethod
    def _paired_boundary_second_derivatives(stress, dx, pairs):
        """Boundary residuals for validated continuous-metal edge pairs.

        ``pairs`` rows are target edge, neighbour edge, target endpoint side,
        and neighbour endpoint side (0=source, 1=destination).
        """
        if pairs is None or pairs.numel() == 0:
            return stress.new_empty(0)
        target_edge, neighbor_edge, target_side, neighbor_side = pairs.long()
        target_boundary_idx = torch.where(target_side == 0, 0, 4)
        target_inner_idx = torch.where(target_side == 0, 1, 3)
        neighbor_inner_idx = torch.where(neighbor_side == 0, 1, 3)
        boundary = stress[target_edge, target_boundary_idx]
        left_slope = (boundary - stress[target_edge, target_inner_idx]) / dx[target_edge]
        right_slope = (stress[neighbor_edge, neighbor_inner_idx] - boundary) / dx[neighbor_edge]
        # Non-uniform three-point stencil. Adjacent wires often have
        # different sample spacing; the equal-dx stencil creates a false
        # residual even for a perfectly linear stress field.
        return 2.0 * (right_slope - left_slope) / (dx[target_edge] + dx[neighbor_edge])

    def _boundary_second_derivatives(self, stress, edge_index, dx):
        """Boundary Korhonen residuals using adjacent edges at shared nodes.

        For edge e=(u,v), the source endpoint uses sigma_e[1],
        sigma_e[0], and the inner sample of every adjacent edge incident
        to u. The destination endpoint analogously uses sigma_e[3],
        sigma_e[4], and adjacent edges incident to v. Reverse/same-segment
        edges are excluded by matching the other endpoint.
        """
        num_edges = edge_index.size(1)
        if num_edges == 0:
            return stress.new_empty(0)

        row, col = edge_index
        num_nodes = int(edge_index.max().item()) + 1 if edge_index.numel() else 0
        device = edge_index.device

        incident_nodes = torch.cat([row, col], dim=0)
        incident_edges = torch.arange(num_edges, device=device).repeat(2)
        incident_other = torch.cat([col, row], dim=0)
        incident_side = torch.cat(
            [
                torch.zeros(num_edges, device=device, dtype=torch.long),
                torch.ones(num_edges, device=device, dtype=torch.long),
            ],
            dim=0,
        )

        order = torch.argsort(incident_nodes)
        sorted_nodes = incident_nodes[order]
        sorted_edges = incident_edges[order]
        sorted_other = incident_other[order]
        sorted_side = incident_side[order]

        node_counts = torch.bincount(sorted_nodes, minlength=num_nodes)
        nonzero = node_counts > 0
        counts = node_counts[nonzero].long()
        if counts.numel() == 0:
            return stress.new_empty(0)

        starts_all = torch.cumsum(node_counts, dim=0) - node_counts
        starts = starts_all[nonzero].long()
        pair_counts = counts * counts
        total_pairs = int(pair_counts.sum().item())
        if total_pairs == 0:
            return stress.new_empty(0)

        group_ids = torch.repeat_interleave(torch.arange(counts.numel(), device=device), pair_counts)
        pair_starts = torch.cumsum(pair_counts, dim=0) - pair_counts
        offsets = torch.arange(total_pairs, device=device) - pair_starts[group_ids]
        degree = counts[group_ids]
        start = starts[group_ids]
        target_pos = start + torch.div(offsets, degree, rounding_mode="floor")
        neighbor_pos = start + offsets.remainder(degree)

        target_edge = sorted_edges[target_pos]
        neighbor_edge = sorted_edges[neighbor_pos]
        target_other = sorted_other[target_pos]
        neighbor_other = sorted_other[neighbor_pos]
        target_side = sorted_side[target_pos]
        neighbor_side = sorted_side[neighbor_pos]

        valid = (target_edge != neighbor_edge) & (target_other != neighbor_other)
        if not torch.any(valid):
            return stress.new_empty(0)

        target_edge = target_edge[valid]
        neighbor_edge = neighbor_edge[valid]
        target_side = target_side[valid]
        neighbor_side = neighbor_side[valid]

        target_boundary_idx = torch.where(target_side == 0, 0, 4)
        target_inner_idx = torch.where(target_side == 0, 1, 3)
        neighbor_inner_idx = torch.where(neighbor_side == 0, 1, 3)

        boundary_value = stress[target_edge, target_boundary_idx]
        current_inner = stress[target_edge, target_inner_idx]
        adjacent_inner = stress[neighbor_edge, neighbor_inner_idx]
        return (current_inner - 2.0 * boundary_value + adjacent_inner) / dx[target_edge].pow(2)


class GEMIRLoss(nn.Module):
    """
    GEMIR objective:
    L1: IR drop MSE
    L2: EM stress MSE
    L3: KCL residual
    L4: steady-state Korhonen residual
    """

    def __init__(
        self,
        lambda_ir=1.0,
        lambda_em=1.0,
        lambda_kcl=0.1,
        lambda_pde=0.1,
        use_kcl_current=False,
        normalize_pde_dx=True,
        ir_supervision_scale=1.0,
        em_supervision_scale=1.0,
        ir_target_scale=1.0,
        em_target_scale=1.0,
        em_loss_mode="mse",
        em_edge_mean_weight=0.0,
        em_slope_weight=0.0,
        em_slope_coefficient=13554.7939,
        em_continuity_weight=0.0,
        em_standardize=False,
        em_mean=0.0,
        em_std=1.0,
        use_physical_edge_labels=False,
        ir_loss_mode="mse",
        ir_mae_weight=0.0,
        ir_mse_weight=1.0,
        ir_log_scale=1.0e4,
        ir_log_eps=1.0e-12,
        ir_bottom_weight=0.0,
        ir_design_mean_weight=0.0,
        ir_hotspot_weight=0.0,
        ir_hotspot_ratio=0.9,
        ir_max_weight=0.0,
        ir_shape_weight=0.0,
        ir_source_weight=0.0,
        ir_edge_voltage_weight=0.0,
        ir_grid_weight=0.0,
        ir_grid_hotspot_weight=0.0,
        ir_grid_hinge_weight=0.0,
        ir_grid_max_weight=0.0,
        physics_reduction="sum",
        pde_use_boundary=False,
        pde_same_layer_only=False,
        pde_length_scale=1.0,
        pde_boundary_collinear_only=False,
        pde_collinear_tolerance=1.0e-4,
        kcl_exclude_sources=False,
        **_,
    ):
        super().__init__()
        self.ir_loss_fn = nn.MSELoss()
        self.em_loss_fn = nn.MSELoss()
        self.kcl_loss_fn = KCLLoss(use_node_current=use_kcl_current, reduction=physics_reduction)
        self.pde_loss_fn = KorhonenPDELoss(
            normalize_dx=normalize_pde_dx,
            use_boundary=bool(pde_use_boundary),
            reduction=physics_reduction,
        )
        self.lambda_ir = lambda_ir
        self.lambda_em = lambda_em
        self.lambda_kcl = lambda_kcl
        self.lambda_pde = lambda_pde
        self.ir_supervision_scale = float(ir_supervision_scale)
        self.em_supervision_scale = float(em_supervision_scale)
        self.ir_target_scale = float(ir_target_scale)
        self.em_target_scale = float(em_target_scale)
        self.em_loss_mode = str(em_loss_mode or "mse").lower()
        self.em_edge_mean_weight = float(em_edge_mean_weight)
        self.em_slope_weight = float(em_slope_weight)
        self.em_slope_coefficient = float(em_slope_coefficient)
        self.em_continuity_weight = float(em_continuity_weight)
        self.em_standardize = bool(em_standardize)
        self.em_mean = float(em_mean)
        self.em_std = max(float(em_std), 1.0e-12)
        if self.em_loss_mode not in {"mse", "rmse"}:
            raise ValueError("em_loss_mode must be 'mse' or 'rmse'")
        if self.em_edge_mean_weight < 0.0:
            raise ValueError("em_edge_mean_weight must be non-negative")
        if self.em_slope_weight < 0.0:
            raise ValueError("em_slope_weight must be non-negative")
        if self.em_continuity_weight < 0.0:
            raise ValueError("em_continuity_weight must be non-negative")
        if self.ir_target_scale <= 0 or self.em_target_scale <= 0:
            raise ValueError("target scales must be positive")
        self.use_physical_edge_labels = bool(use_physical_edge_labels)
        self.ir_loss_mode = str(ir_loss_mode or "mse").lower()
        self.ir_mae_weight = float(ir_mae_weight)
        self.ir_mse_weight = float(ir_mse_weight)
        if self.ir_mse_weight < 0.0:
            raise ValueError("ir_mse_weight must be non-negative")
        if self.ir_mae_weight < 0.0:
            raise ValueError("ir_mae_weight must be non-negative")
        self.ir_log_scale = float(ir_log_scale)
        self.ir_log_eps = float(ir_log_eps)
        self.ir_bottom_weight = float(ir_bottom_weight)
        self.ir_design_mean_weight = float(ir_design_mean_weight)
        self.ir_hotspot_weight = float(ir_hotspot_weight)
        self.ir_hotspot_ratio = float(ir_hotspot_ratio)
        self.ir_max_weight = float(ir_max_weight)
        self.ir_shape_weight = float(ir_shape_weight)
        self.ir_source_weight = float(ir_source_weight)
        self.ir_edge_voltage_weight = float(ir_edge_voltage_weight)
        if self.ir_edge_voltage_weight < 0:
            raise ValueError("ir_edge_voltage_weight must be non-negative")
        self.ir_grid_weight = float(ir_grid_weight)
        self.ir_grid_hotspot_weight = float(ir_grid_hotspot_weight)
        self.ir_grid_hinge_weight = float(ir_grid_hinge_weight)
        self.ir_grid_max_weight = float(ir_grid_max_weight)
        if not 0.0 < self.ir_hotspot_ratio <= 1.0:
            raise ValueError("ir_hotspot_ratio must be in (0, 1].")
        self.pde_same_layer_only = bool(pde_same_layer_only)
        self.pde_length_scale = float(pde_length_scale)
        self.pde_boundary_collinear_only = bool(pde_boundary_collinear_only)
        self.pde_collinear_tolerance = float(pde_collinear_tolerance)
        self.kcl_exclude_sources = bool(kcl_exclude_sources)

    @staticmethod
    def _edge_resistance(data):
        if hasattr(data, "edge_resistance"):
            return data.edge_resistance
        return data.edge_attr[:, 0]

    @staticmethod
    def _edge_length(data):
        if hasattr(data, "edge_length"):
            return data.edge_length
        return data.edge_attr[:, 2]

    @staticmethod
    def _node_current(data):
        return data.node_current if hasattr(data, "node_current") else None

    @staticmethod
    def _kcl_edge_mask(data):
        return data.kcl_edge_mask.bool() if hasattr(data, "kcl_edge_mask") else None

    def _kcl_node_mask(self, data):
        sampled = getattr(data, "node_loss_mask", None)
        if not self.kcl_exclude_sources:
            return sampled
        if not hasattr(data, "source_node_mask"):
            raise ValueError("kcl_exclude_sources requires data.source_node_mask.")
        mask = ~data.source_node_mask.bool()
        return mask if sampled is None else mask & sampled.bool()

    def _edge_label_mask(self, data):
        if not self.use_physical_edge_labels:
            return None
        if hasattr(data, "edge_label_mask"):
            return data.edge_label_mask.bool()
        if hasattr(data, "kcl_edge_mask"):
            return data.kcl_edge_mask.bool()
        return None

    def _pde_edge_mask(self, data):
        """Select physical, same-layer metal segments for the 1-D PDE.

        Cross-layer vias have no meaningful in-plane line length. Treating
        their placeholder length as a metal-segment spacing makes them
        dominate the second-derivative loss by several orders of magnitude.
        """
        mask = self._edge_label_mask(data)
        if not self.pde_same_layer_only:
            return mask
        if not hasattr(data, "x"):
            raise ValueError("pde_same_layer_only requires node features containing the metal layer.")
        row, col = data.edge_index
        layers = _metal_layer_values(data)
        same_layer = torch.isclose(layers[row], layers[col], rtol=0.0, atol=1.0e-6)
        return same_layer if mask is None else (mask & same_layer)

    def _pde_boundary_pairs(self, data, edge_index, edge_mask=None):
        """Find straight, same-width segments meeting at a shared endpoint.

        Same-layer filtering is performed by ``_pde_edge_mask``. This final
        geometry test rejects vias, bends, crossings, and reverse duplicate
        edges, leaving only a physically continuous 1-D metal line.
        """
        if not self.pde_boundary_collinear_only:
            return None
        if not hasattr(data, "pos"):
            raise ValueError("collinear PDE boundaries require data.pos")
        num_edges = edge_index.size(1)
        if num_edges == 0:
            return edge_index.new_empty((4, 0))

        row, col = edge_index
        device = edge_index.device
        incident_nodes = torch.cat([row, col])
        incident_edges = torch.arange(num_edges, device=device).repeat(2)
        incident_other = torch.cat([col, row])
        incident_side = torch.cat([
            torch.zeros(num_edges, device=device, dtype=torch.long),
            torch.ones(num_edges, device=device, dtype=torch.long),
        ])
        order = torch.argsort(incident_nodes)
        nodes = incident_nodes[order]
        edges = incident_edges[order]
        other = incident_other[order]
        sides = incident_side[order]
        unique_nodes, counts = torch.unique_consecutive(nodes, return_counts=True)
        pair_counts = counts * counts
        total = int(pair_counts.sum().item())
        if total == 0:
            return edge_index.new_empty((4, 0))
        starts = torch.cumsum(counts, dim=0) - counts
        groups = torch.repeat_interleave(torch.arange(counts.numel(), device=device), pair_counts)
        pair_starts = torch.cumsum(pair_counts, dim=0) - pair_counts
        offsets = torch.arange(total, device=device) - pair_starts[groups]
        degree = counts[groups]
        target_pos = starts[groups] + torch.div(offsets, degree, rounding_mode="floor")
        neighbor_pos = starts[groups] + offsets.remainder(degree)

        target_edge = edges[target_pos]
        neighbor_edge = edges[neighbor_pos]
        target_other = other[target_pos]
        neighbor_other = other[neighbor_pos]
        shared = unique_nodes[groups]
        valid = (target_edge != neighbor_edge) & (target_other != neighbor_other)

        pos = data.pos.to(device=device)
        vector_a = pos[target_other] - pos[shared]
        vector_b = pos[neighbor_other] - pos[shared]
        norm_product = vector_a.norm(dim=-1) * vector_b.norm(dim=-1)
        cosine = (vector_a * vector_b).sum(dim=-1) / norm_product.clamp_min(1.0e-12)
        valid &= norm_product > 0
        valid &= cosine <= (-1.0 + self.pde_collinear_tolerance)

        # A straight-looking path through a branch/via junction is not a
        # single 1-D metal segment: current and stress slope can change there.
        # Count each physical resistor once (kcl_edge_mask) and retain only
        # degree-two junctions with no explicit current injection.
        physical_mask = getattr(data, "kcl_edge_mask", None)
        if physical_mask is not None:
            physical_edges = data.edge_index[:, physical_mask.bool()]
        else:
            physical_edges = data.edge_index
        physical_degree = torch.bincount(
            physical_edges.reshape(-1), minlength=int(data.num_nodes)
        )
        valid &= physical_degree[shared] == 2
        if hasattr(data, "node_current"):
            injection = data.node_current.view(-1).to(device=device)
            valid &= torch.isclose(injection[shared], injection.new_zeros(()), rtol=0.0, atol=1.0e-15)

        edge_attr = getattr(data, "edge_attr_raw", getattr(data, "edge_attr", None))
        if edge_attr is not None and edge_attr.size(-1) >= 4:
            widths = edge_attr[:, 3]
            if edge_mask is not None:
                widths = widths[edge_mask]
            valid &= torch.isclose(
                widths[target_edge], widths[neighbor_edge], rtol=1.0e-5, atol=1.0e-8
            )
            currents = edge_attr[:, 1].abs()
            if edge_mask is not None:
                currents = currents[edge_mask]
            valid &= torch.isclose(
                currents[target_edge], currents[neighbor_edge], rtol=1.0e-3, atol=1.0e-12
            )

        return torch.stack([
            target_edge[valid], neighbor_edge[valid], sides[target_pos][valid], sides[neighbor_pos][valid]
        ])

    def compute_loss_components(self, predictions, targets, data):
        ir_drop_pred, em_stress_pred = predictions
        components = {}
        components.update(self.compute_ir_components(ir_drop_pred, targets, data))
        components.update(self.compute_em_components(em_stress_pred, targets, data))
        return components

    def edge_voltage_loss(self, physical_ir, data):
        """Ohm's law in voltage units, using one copy of each physical edge.

        The five existing edge inputs define the signed voltage difference.
        Unlike KCL this residual never divides by a resistance. Spatial tiles
        contribute edges touching supervised roots, excluding context-only edges.
        """
        attributes = getattr(data, "edge_attr_raw", None)
        if attributes is None:
            attributes = data.edge_attr
        if attributes.size(-1) != 5:
            raise ValueError("Edge voltage loss requires the original five edge inputs")
        mask = getattr(data, "kcl_edge_mask", None)
        mask = (torch.ones(attributes.size(0), dtype=torch.bool, device=attributes.device)
                if mask is None else mask.bool())
        if hasattr(data, "edge_label_mask"):
            mask = mask & data.edge_label_mask.bool()
        elif hasattr(data, "node_loss_mask"):
            row, col = data.edge_index
            roots = data.node_loss_mask.bool()
            mask = mask & (roots[row] | roots[col])
        if not torch.any(mask):
            return physical_ir.sum() * 0.0
        row, col = data.edge_index[:, mask]
        attributes = attributes[mask]
        expected = attributes[:, 0] * attributes[:, 1].abs() * attributes[:, 4]
        values = physical_ir.reshape(-1)
        residual = (values[col] - values[row] - expected) * self.ir_target_scale
        return residual.square().mean()

    def compute_ir_components(self, ir_drop_pred, targets, data):
        ir_drop_target, em_stress_target = targets

        ir_drop_target = ir_drop_target.view_as(ir_drop_pred)

        ir_drop_pred_physical = decode_ir_prediction(
            ir_drop_pred,
            self.ir_loss_mode,
            log_eps=self.ir_log_eps,
        )
        if self.ir_loss_mode == "mse":
            ir_drop_pred_physical = ir_drop_pred_physical / self.ir_target_scale
        node_mask = getattr(data, "node_loss_mask", None)
        l1_ir_raw = self.ir_loss_fn(
            ir_drop_pred_physical if node_mask is None else ir_drop_pred_physical[node_mask],
            ir_drop_target if node_mask is None else ir_drop_target[node_mask],
        )
        if self.ir_loss_mode == "mse":
            ir_pred_for_loss = ir_drop_pred
            ir_target_for_loss = ir_drop_target * self.ir_target_scale
        elif self.ir_loss_mode in {"log", "ln", "natural_log"}:
            ir_pred_for_loss = ir_drop_pred
            ir_target_for_loss = encode_ir_target(
                ir_drop_target,
                self.ir_loss_mode,
                log_eps=self.ir_log_eps,
                log_scale=self.ir_log_scale,
            )
        else:
            ir_pred_for_loss = encode_ir_target(
                ir_drop_pred_physical,
                self.ir_loss_mode,
                log_eps=self.ir_log_eps,
                log_scale=self.ir_log_scale,
            )
            ir_target_for_loss = encode_ir_target(
                ir_drop_target,
                self.ir_loss_mode,
                log_eps=self.ir_log_eps,
                log_scale=self.ir_log_scale,
            )
        source_aux = ir_drop_pred.new_zeros(())
        if self.ir_source_weight > 0.0:
            source_mask = data.source_node_mask.bool()
            if node_mask is not None:
                source_mask = source_mask & node_mask
            if torch.any(source_mask):
                source_aux = self.ir_source_weight * self.ir_loss_fn(
                    ir_pred_for_loss[source_mask] * self.ir_supervision_scale,
                    ir_target_for_loss[source_mask] * self.ir_supervision_scale,
                )
        if node_mask is not None:
            ir_pred_for_loss = ir_pred_for_loss[node_mask]
            ir_target_for_loss = ir_target_for_loss[node_mask]
        l1_ir = self.ir_mse_weight * self.ir_loss_fn(
            ir_pred_for_loss * self.ir_supervision_scale,
            ir_target_for_loss * self.ir_supervision_scale,
        )
        l1_ir = l1_ir + source_aux
        # Grid metrics are evaluated on the bottom-metal voltage-drop map. Keep the
        # all-node MSE as the primary term, and optionally add small auxiliary
        # terms that prevent the decoder from collapsing every design to the
        # same mean/peak.  These operate in the same linearly encoded units as
        # L1 and therefore do not change inference or the physical KCL units.
        ir_aux = ir_drop_pred.new_zeros(())
        if self.ir_mae_weight > 0.0:
            ir_aux = self.ir_mae_weight * (
                (ir_pred_for_loss - ir_target_for_loss) * self.ir_supervision_scale
            ).abs().mean()
        if any(
            weight > 0.0
            for weight in (
                self.ir_bottom_weight,
                self.ir_design_mean_weight,
                self.ir_hotspot_weight,
                self.ir_max_weight,
                self.ir_shape_weight,
                self.ir_grid_weight,
                self.ir_grid_hotspot_weight,
                self.ir_grid_hinge_weight,
                self.ir_grid_max_weight,
            )
        ):
            pred_scaled = ir_pred_for_loss * self.ir_supervision_scale
            target_scaled = ir_target_for_loss * self.ir_supervision_scale
            if hasattr(data, "x") and data.x.size(-1) >= 2:
                layers = _metal_layer_values(data)
                if node_mask is not None:
                    layers = layers[node_mask]
                bottom_mask = torch.isclose(
                    layers, layers.detach().amin(), rtol=0.0, atol=1.0e-6
                )
            else:
                bottom_mask = torch.ones(
                    target_scaled.size(0), device=target_scaled.device, dtype=torch.bool
                )
            bottom_pred = pred_scaled.view(-1)[bottom_mask]
            bottom_target = target_scaled.view(-1)[bottom_mask]
            if bottom_target.numel() == 0:
                bottom_pred = pred_scaled.view(-1)
                bottom_target = target_scaled.view(-1)

            if self.ir_bottom_weight > 0.0:
                ir_aux = ir_aux + self.ir_bottom_weight * self.ir_loss_fn(bottom_pred, bottom_target)
            if self.ir_design_mean_weight > 0.0:
                ir_aux = ir_aux + self.ir_design_mean_weight * (
                    pred_scaled.mean() - target_scaled.mean()
                ).pow(2)
            if self.ir_hotspot_weight > 0.0:
                threshold = bottom_target.detach().amax() * self.ir_hotspot_ratio
                hotspot_mask = bottom_target >= threshold
                if torch.any(hotspot_mask):
                    ir_aux = ir_aux + self.ir_hotspot_weight * self.ir_loss_fn(
                        bottom_pred[hotspot_mask], bottom_target[hotspot_mask]
                    )
            if self.ir_max_weight > 0.0:
                ir_aux = ir_aux + self.ir_max_weight * (
                    bottom_pred.amax() - bottom_target.detach().amax()
                ).pow(2)
            if self.ir_shape_weight > 0.0 and bottom_target.numel() > 1:
                # Give every design equal influence on the spatial IR shape,
                # independently of its absolute voltage range. The base MSE
                # and the mean/max auxiliaries still determine physical scale.
                pred_centered = bottom_pred - bottom_pred.mean()
                target_centered = bottom_target - bottom_target.mean()
                pred_shape = pred_centered / pred_centered.square().mean().sqrt().clamp_min(1.0e-6)
                target_shape = target_centered / target_centered.square().mean().sqrt().clamp_min(1.0e-6)
                ir_aux = ir_aux + self.ir_shape_weight * self.ir_loss_fn(pred_shape, target_shape)

            grid_weights = (
                self.ir_grid_weight,
                self.ir_grid_hotspot_weight,
                self.ir_grid_hinge_weight,
                self.ir_grid_max_weight,
            )
            if any(weight > 0.0 for weight in grid_weights):
                if not hasattr(data, "ir_grid_target") or not hasattr(data, "ir_grid_shape"):
                    raise ValueError("IR grid loss requires attach_ir_grid_target=true in the dataset config.")
                rows, cols = (int(value) for value in data.ir_grid_shape.reshape(-1)[:2])
                grid_target = data.ir_grid_target.reshape(rows, cols).to(ir_drop_pred_physical.dtype)
                grid_pred = prediction_to_ir_grid(
                    ir_drop_pred_physical,
                    data.pos,
                    _metal_layer_values(data),
                    (rows, cols),
                )
                grid_pred = grid_pred * self.ir_target_scale * self.ir_supervision_scale
                grid_target = grid_target * self.ir_target_scale * self.ir_supervision_scale
                grid_error = (grid_pred - grid_target).pow(2)
                if self.ir_grid_weight > 0.0:
                    ir_aux = ir_aux + self.ir_grid_weight * grid_error.mean()
                peak = grid_target.detach().amax()
                hot = grid_target >= self.ir_hotspot_ratio * peak
                if self.ir_grid_hotspot_weight > 0.0 and torch.any(hot):
                    ir_aux = ir_aux + self.ir_grid_hotspot_weight * grid_error[hot].mean()
                if self.ir_grid_hinge_weight > 0.0 and torch.any(hot):
                    missed = torch.relu(self.ir_hotspot_ratio * peak - grid_pred[hot])
                    ir_aux = ir_aux + self.ir_grid_hinge_weight * missed.pow(2).mean()
                if self.ir_grid_max_weight > 0.0:
                    ir_aux = ir_aux + self.ir_grid_max_weight * (
                        grid_pred.amax() - peak
                    ).pow(2)
        edge_voltage = ir_drop_pred.new_zeros(())
        if self.ir_edge_voltage_weight > 0:
            edge_voltage = self.edge_voltage_loss(ir_drop_pred_physical, data)
            ir_aux = ir_aux + self.ir_edge_voltage_weight * edge_voltage
        l1_ir = l1_ir + ir_aux
        if self.lambda_kcl:
            l3_kcl = self.kcl_loss_fn(
                ir_drop_pred_physical,
                data.edge_index,
                self._edge_resistance(data),
                node_current=self._node_current(data),
                edge_mask=self._kcl_edge_mask(data),
                node_mask=self._kcl_node_mask(data),
            )
        else:
            l3_kcl = ir_drop_pred.new_zeros(())
        return {
            "l1_ir": l1_ir,
            "l3_kcl": l3_kcl,
            "l1_ir_raw": l1_ir_raw,
            "l1_ir_aux": ir_aux,
            "l_ir_edge_voltage": edge_voltage,
        }

    def compute_em_components(self, em_stress_pred, targets, data):
        ir_drop_target, em_stress_target = targets

        em_stress_target = em_stress_target.view_as(em_stress_pred)
        if self.em_standardize:
            em_stress_pred_physical = decode_em_prediction(
                em_stress_pred,
                standardize=True,
                mean=self.em_mean,
                std=self.em_std,
            )
            em_stress_target_encoded = encode_em_target(
                em_stress_target,
                standardize=True,
                mean=self.em_mean,
                std=self.em_std,
            )
            em_stress_pred_encoded = em_stress_pred
        else:
            em_stress_pred_physical = em_stress_pred / self.em_target_scale
            em_stress_target_encoded = em_stress_target * self.em_target_scale
            em_stress_pred_encoded = em_stress_pred

        edge_label_mask = self._edge_label_mask(data)
        if edge_label_mask is not None:
            em_stress_pred_for_label = em_stress_pred_encoded[edge_label_mask]
            em_stress_pred_physical_for_label = em_stress_pred_physical[edge_label_mask]
            em_stress_target_for_label = em_stress_target[edge_label_mask]
            em_stress_target_encoded_for_label = em_stress_target_encoded[edge_label_mask]
        else:
            em_stress_pred_for_label = em_stress_pred_encoded
            em_stress_pred_physical_for_label = em_stress_pred_physical
            em_stress_target_for_label = em_stress_target
            em_stress_target_encoded_for_label = em_stress_target_encoded
        l2_em_raw = torch.mean(torch.sum((em_stress_pred_physical_for_label - em_stress_target_for_label).pow(2), dim=-1))
        em_residual = (
            (em_stress_pred_for_label - em_stress_target_encoded_for_label)
            * self.em_supervision_scale
        )
        l2_em_base = torch.mean(torch.sum(em_residual.pow(2), dim=-1))
        # A five-point common-mode residual accounts for most of the observed
        # Table-4 error.  Multiplication by the output width keeps this term on
        # the same scale as the sum-over-five-points MSE.
        l2_em_mean_aux = em_residual.mean(dim=-1).pow(2).mean() * em_residual.size(-1)
        l2_em_slope_aux = em_residual.new_zeros(())
        if self.em_slope_weight > 0.0:
            required = ("edge_current", "edge_resistance", "edge_direction")
            missing = [name for name in required if not hasattr(data, name)]
            if missing:
                raise ValueError(
                    "EM slope loss requires graph attributes: " + ", ".join(missing)
                )
            # ``edge_current`` is signed for reverse duplicate edges, while
            # I_E is a non-negative magnitude and C_E
            # carries orientation separately.
            current = data.edge_current.reshape(-1).abs()
            resistance = data.edge_resistance.reshape(-1)
            direction = data.edge_direction.reshape(-1)
            if edge_label_mask is not None:
                current = current[edge_label_mask]
                resistance = resistance[edge_label_mask]
                direction = direction[edge_label_mask]
            predicted_slope = (
                em_stress_pred_physical_for_label[:, -1]
                - em_stress_pred_physical_for_label[:, 0]
            )
            physical_slope = (
                -self.em_slope_coefficient * current * resistance * direction
            )
            # Keep this auxiliary in the same encoded scale as L2.  In the
            # generated ICCAD data the physical relation is exact:
            # sigma_4-sigma_0 = -13554.7939 * I_E * R * C_E (10^6 Pa).
            slope_scale = (1.0 / self.em_std) if self.em_standardize else self.em_target_scale
            l2_em_slope_aux = torch.mean(
                (
                    (predicted_slope - physical_slope)
                    * slope_scale
                    * self.em_supervision_scale
                ).pow(2)
            )
        l2_em_continuity_aux = em_residual.new_zeros(())
        if self.em_continuity_weight > 0.0:
            physical_edge_index = data.edge_index
            if edge_label_mask is not None:
                physical_edge_index = physical_edge_index[:, edge_label_mask]
            endpoint_nodes = torch.cat(
                [physical_edge_index[0], physical_edge_index[1]], dim=0
            )
            endpoint_stress = torch.cat(
                [
                    em_stress_pred_physical_for_label[:, 0],
                    em_stress_pred_physical_for_label[:, -1],
                ],
                dim=0,
            )
            node_sum = endpoint_stress.new_zeros(int(data.num_nodes))
            node_count = endpoint_stress.new_zeros(int(data.num_nodes))
            node_sum.index_add_(0, endpoint_nodes, endpoint_stress)
            node_count.index_add_(0, endpoint_nodes, torch.ones_like(endpoint_stress))
            node_mean = node_sum / node_count.clamp_min(1.0)
            shared = node_count[endpoint_nodes] > 1.0
            if torch.any(shared):
                continuity_scale = (
                    (1.0 / self.em_std) if self.em_standardize else self.em_target_scale
                )
                endpoint_error = (
                    endpoint_stress[shared] - node_mean[endpoint_nodes[shared]]
                ) * continuity_scale * self.em_supervision_scale
                l2_em_continuity_aux = endpoint_error.square().mean()
        l2_em = (
            l2_em_base
            + self.em_edge_mean_weight * l2_em_mean_aux
            + self.em_slope_weight * l2_em_slope_aux
            + self.em_continuity_weight * l2_em_continuity_aux
        )
        if self.em_loss_mode == "rmse":
            # The reported metric is macro-averaged per-design RMSE. Taking the
            # root here preserves the five-point squared residual while making
            # each design contribute on a comparable scale.
            l2_em = torch.sqrt(l2_em + 1.0e-12)
        if self.lambda_pde:
            pde_edge_mask = self._pde_edge_mask(data)
            if pde_edge_mask is not None:
                pde_edge_index = data.edge_index[:, pde_edge_mask]
                boundary_pairs = self._pde_boundary_pairs(data, pde_edge_index, pde_edge_mask)
                l4_pde = self.pde_loss_fn(
                    em_stress_pred_physical[pde_edge_mask],
                    self._edge_length(data)[pde_edge_mask] * self.pde_length_scale,
                    pde_edge_index,
                    boundary_pairs=boundary_pairs,
                    reference_length=(data.pde_reference_length * self.pde_length_scale
                                      if hasattr(data, "pde_reference_length") else None),
                )
            else:
                boundary_pairs = self._pde_boundary_pairs(data, data.edge_index)
                l4_pde = self.pde_loss_fn(
                    em_stress_pred_physical,
                    self._edge_length(data) * self.pde_length_scale,
                    data.edge_index,
                    boundary_pairs=boundary_pairs,
                    reference_length=(data.pde_reference_length * self.pde_length_scale
                                      if hasattr(data, "pde_reference_length") else None),
                )
        else:
            l4_pde = em_stress_pred.new_zeros(())

        return {
            "l2_em": l2_em,
            "l2_em_base": l2_em_base,
            "l2_em_mean_aux": l2_em_mean_aux,
            "l2_em_slope_aux": l2_em_slope_aux,
            "l2_em_continuity_aux": l2_em_continuity_aux,
            "l4_pde": l4_pde,
            "l2_em_raw": l2_em_raw,
        }

    def task_losses(self, predictions, targets, data):
        components = self.compute_loss_components(predictions, targets, data)
        ir_task = self.lambda_ir * components["l1_ir"] + self.lambda_kcl * components["l3_kcl"]
        em_task = self.lambda_em * components["l2_em"] + self.lambda_pde * components["l4_pde"]
        total = ir_task + em_task
        return total, ir_task, em_task, components

    def forward(self, predictions, targets, data, model=None, **_):
        total, ir_task, em_task, components = self.task_losses(predictions, targets, data)
        loss_dict = {
            "total": total.item(),
            "ir_task": ir_task.item(),
            "em_task": em_task.item(),
            "l1_ir": components["l1_ir"].item(),
            "l2_em": components["l2_em"].item(),
            "l3_kcl": components["l3_kcl"].item(),
            "l4_pde": components["l4_pde"].item(),
            "l1_ir_raw": components["l1_ir_raw"].item(),
            "l2_em_raw": components["l2_em_raw"].item(),
            "w_l1_ir": (self.lambda_ir * components["l1_ir"]).item(),
            "w_l2_em": (self.lambda_em * components["l2_em"]).item(),
            "w_l3_kcl": (self.lambda_kcl * components["l3_kcl"]).item(),
            "w_l4_pde": (self.lambda_pde * components["l4_pde"]).item(),
        }
        return total, loss_dict

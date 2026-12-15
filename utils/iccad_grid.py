"""Bottom-layer voltage-drop grid alignment and sampling."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


CSV_GRID_PITCH = 2000.0


def load_ir_grid(raw_dir, design):
    raw_dir = Path(raw_dir)
    candidates = [
        raw_dir / design / f"{design}_ir_drop.csv",
        raw_dir / f"{design}_ir_drop.csv",
    ]
    for path in candidates:
        if path.exists():
            return torch.from_numpy(np.loadtxt(path, delimiter=",").astype(np.float32))
    raise FileNotFoundError(candidates[0])


def _layer_grid(values, pos, layer_values, layer):
    mask = torch.isclose(layer_values, layer_values.new_tensor(layer), atol=1.0e-6, rtol=0.0)
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    coords = pos[indices]
    x_values = torch.unique(coords[:, 0], sorted=True)
    y_values = torch.unique(coords[:, 1], sorted=True)
    if x_values.numel() * y_values.numel() != indices.numel():
        raise ValueError("bottom-layer nodes do not form a dense rectangular grid")
    x_order = torch.argsort(coords[:, 0], stable=True)
    indices = indices[x_order]
    coords = coords[x_order]
    y_order = torch.argsort(coords[:, 1], stable=True)
    indices = indices[y_order]
    return values.view(-1)[indices].reshape(y_values.numel(), x_values.numel()), x_values, y_values


def _fractional_index(axis, query):
    axis = axis.to(dtype=torch.float64)
    query = query.to(dtype=torch.float64)
    if axis.numel() == 1:
        return torch.zeros_like(query)
    right = torch.searchsorted(axis, query.contiguous()).clamp(1, axis.numel() - 1)
    left = right - 1
    fraction = (query - axis[left]) / (axis[right] - axis[left]).clamp_min(1.0e-12)
    return (left.to(query.dtype) + fraction).clamp(0.0, float(axis.numel() - 1))


def prediction_to_ir_grid(values, pos, layer_values, target_shape, layer=None, pitch=CSV_GRID_PITCH):
    """Sample the M1 node lattice at the physical CSV pixel coordinates."""
    if layer is None:
        layer = float(layer_values.min().item())
    grid, x_values, y_values = _layer_grid(values, pos, layer_values, layer)
    rows, cols = (int(value) for value in target_shape)
    # The released CSV uses x as rows and y as columns.
    x_query = torch.arange(rows, dtype=torch.float64, device=grid.device) * float(pitch)
    y_query = torch.arange(cols, dtype=torch.float64, device=grid.device) * float(pitch)
    x_index = _fractional_index(x_values.to(grid.device), x_query)
    y_index = _fractional_index(y_values.to(grid.device), y_query)

    def normalise(index, size):
        return torch.zeros_like(index) if size == 1 else 2.0 * index / (size - 1) - 1.0

    u = normalise(x_index, x_values.numel())
    v = normalise(y_index, y_values.numel())
    sample = torch.stack(
        [u[:, None].expand(rows, cols), v[None, :].expand(rows, cols)], dim=-1
    )[None]
    return F.grid_sample(
        grid[None, None].float(),
        sample.to(device=grid.device, dtype=torch.float32),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0].to(values.dtype)

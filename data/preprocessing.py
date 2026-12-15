"""Physical graph construction from netlists and supervised target files."""
import math
import re
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data
from data import emsolver
from data.features import BASE_NODE_FEATURES,EDGE_FEATURES,nearest_supply_resistances
DESIGN_RE = re.compile(r"^(fake|real)design(\d+)$")

def design_paths(raw_dir, design_name):
    root=Path(raw_dir)
    base=root/design_name if (root/design_name/(design_name+'.sp')).exists() else root
    return dict(sp=base/(design_name+'.sp'), ir_drop_txt=base/(design_name+'.ir_drop.txt'),
        ir_drop_grid=base/(design_name+'_ir_drop.csv'))

def natural_design_key(path):
    stem = Path(path).stem
    match = DESIGN_RE.match(stem)
    if not match:
        return (2, stem)
    kind, idx = match.groups()
    return (0 if kind == "fake" else 1, int(idx))

def load_grid(path):
    return np.loadtxt(path, delimiter=",", dtype=np.float64)

def load_ir_drop_labels(path):
    """Load node-level voltage and IR-drop labels from *.ir_drop.txt."""
    labels = {}
    path = Path(path)
    if not path.exists():
        return labels

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        header = handle.readline().strip().split()
        index = {name: idx for idx, name in enumerate(header)}
        node_idx = index.get("node", 0)
        voltage_idx = index.get("voltage_V", index.get("voltage", 1))
        ir_idx = index.get("ir_drop_V", index.get("ir_drop", 2))
        for line in handle:
            parts = line.strip().split()
            if len(parts) <= max(node_idx, voltage_idx, ir_idx):
                continue
            try:
                voltage = float(parts[voltage_idx])
                ir_drop = float(parts[ir_idx])
            except ValueError:
                continue
            if not (math.isfinite(voltage) and math.isfinite(ir_drop)):
                continue
            labels[parts[node_idx]] = {
                "voltage": voltage,
                "ir_drop": ir_drop,
            }
    return labels

def grid_sample(grid, x, y, bounds):
    min_x, max_x, min_y, max_y = bounds
    rows, cols = grid.shape
    x_den = max(max_x - min_x, 1.0)
    y_den = max(max_y - min_y, 1.0)
    gx = int(round((x - min_x) / x_den * (cols - 1)))
    gy = int(round((y - min_y) / y_den * (rows - 1)))
    gx = min(max(gx, 0), cols - 1)
    gy = min(max(gy, 0), rows - 1)
    return float(grid[gy, gx])

def node_info(node_name):
    parsed = emsolver.parse_node_name(node_name)
    if parsed is None:
        return {"net": 0, "layer": 0, "x": 0.0, "y": 0.0}
    return parsed

def span_coordinate_encoding(xy):
    """Encode x/y with one sine/cosine pair after per-design span scaling."""
    xy = np.asarray(xy, dtype=np.float64)
    minimum = xy.min(axis=0)
    span = np.maximum(xy.max(axis=0) - minimum, 1.0e-12)
    angle = (xy - minimum) / span * (2.0 * math.pi)
    return np.column_stack(
        [np.sin(angle[:, 0]), np.cos(angle[:, 0]), np.sin(angle[:, 1]), np.cos(angle[:, 1])]
    ).astype(np.float32)

def build_graph_from_raw_design(
    design_name,
    raw_dir,
    metal_layers=None,
    bidirectional=True,
    orient_by_current=False,
    stress_scale=1e6,
):
    raw_dir = Path(raw_dir)
    paths = design_paths(raw_dir, design_name)
    sp_path = paths["sp"]
    ir_drop_txt_path = paths["ir_drop_txt"]
    ir_drop_grid_path = paths["ir_drop_grid"]

    missing = [str(path) for path in (sp_path,) if not path.exists()]
    if not ir_drop_txt_path.exists() and not ir_drop_grid_path.exists():
        missing.append(str(ir_drop_txt_path))
    if missing:
        raise FileNotFoundError(f"Missing files for {design_name}: {missing}")

    resistors, current_sources, voltage_sources, all_netlist_nodes, _ = emsolver.parse_netlist(
        sp_path,
        metal_layers=metal_layers,
    )
    if not resistors:
        raise ValueError(f"No resistors found for {design_name} with metal_layers={metal_layers}")

    ir_drop_grid = load_grid(ir_drop_grid_path) if ir_drop_grid_path.exists() else None
    ir_drop_labels = load_ir_drop_labels(ir_drop_txt_path)

    current_by_node, voltage_by_node = emsolver.source_maps(current_sources, voltage_sources)
    source_voltage = max([source["V"] for source in voltage_sources], default=1.1)

    netlist_node_set = {node for node in all_netlist_nodes if node != "0"}
    node_names = sorted(netlist_node_set | set(ir_drop_labels))
    node_to_idx = {node: idx for idx, node in enumerate(node_names)}
    infos = {node: node_info(node) for node in node_names}
    xs = [info["x"] for info in infos.values()]
    ys = [info["y"] for info in infos.values()]
    bounds = (min(xs), max(xs), min(ys), max(ys))

    node_voltage = {}
    node_current_physical = {}
    node_ir_drop = {}

    for node in node_names:
        info = infos[node]
        label = ir_drop_labels.get(node)
        physical_current = current_by_node.get(node, 0.0)

        if label is not None:
            ir_drop = float(label["ir_drop"])
            voltage = float(label["voltage"])
        else:
            sampled_ir = grid_sample(ir_drop_grid, info["x"], info["y"], bounds) if ir_drop_grid is not None else 0.0
            voltage = voltage_by_node.get(node, source_voltage - sampled_ir)
            ir_drop = float(source_voltage - voltage)

        node_voltage[node] = float(voltage)
        node_current_physical[node] = float(physical_current)
        node_ir_drop[node] = float(ir_drop)

    stress_data = emsolver.calculate_absolute_em_stress(resistors, node_voltage, node_names)
    if len(stress_data) != len(resistors):
        raise RuntimeError(f"EM stress extraction failed for {design_name}")

    edge_index = []
    edge_attr_raw = []
    edge_resistance = []
    edge_length = []
    edge_current = []
    edge_y = []
    edge_direction = []
    kcl_edge_mask = []
    physical_edge_pairs = []

    def append_edge(src, dst, current_magnitude, resistance, length, width, stress_samples, direction, physical):
        edge_index.append([node_to_idx[src], node_to_idx[dst]])
        edge_attr_raw.append([resistance, current_magnitude, length, width, direction])
        edge_resistance.append(resistance)
        edge_length.append(length)
        edge_current.append(current_magnitude * direction)
        edge_y.append(stress_samples)
        edge_direction.append(direction)
        kcl_edge_mask.append(physical)

    for resistor, stress in zip(resistors, stress_data):
        n1, n2 = resistor["n1"], resistor["n2"]
        resistance = max(float(resistor["R"]), 1e-12)
        length = max(float(resistor.get("L", 1.0)), 1e-12)
        width = max(float(resistor.get("W", 1.0)), 1e-12)
        voltage_drop = node_voltage[n1] - node_voltage[n2]
        current = voltage_drop / resistance

        samples = np.asarray(stress["stress_samples_abs_Pascals"], dtype=np.float64) / float(stress_scale)
        if not np.all(np.isfinite(samples)):
            samples = np.zeros(5, dtype=np.float64)

        src, dst = n1, n2
        directed_current = current
        directed_samples = samples
        if orient_by_current and directed_current < 0:
            src, dst = n2, n1
            directed_current = -directed_current
            directed_samples = samples[::-1]

        current_magnitude = abs(directed_current)
        physical_edge_pairs.append((node_to_idx[src], node_to_idx[dst]))
        append_edge(src, dst, current_magnitude, resistance, length, width, directed_samples, 1.0, True)
        if bidirectional:
            append_edge(dst, src, current_magnitude, resistance, length, width, directed_samples[::-1], -1.0, False)

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr_raw = torch.tensor(edge_attr_raw, dtype=torch.float32)
    edge_resistance = torch.tensor(edge_resistance, dtype=torch.float32)
    edge_length = torch.tensor(edge_length, dtype=torch.float32)
    edge_current = torch.tensor(edge_current, dtype=torch.float32)
    edge_y = torch.tensor(np.asarray(edge_y), dtype=torch.float32)
    edge_direction = torch.tensor(edge_direction, dtype=torch.float32)
    kcl_edge_mask = torch.tensor(kcl_edge_mask, dtype=torch.bool)

    # Undirected physical degree, one entry per resistor.
    degree = torch.zeros(len(node_names), dtype=torch.float32)
    if physical_edge_pairs:
        physical_src = torch.tensor([src for src, _ in physical_edge_pairs], dtype=torch.long)
        physical_dst = torch.tensor([dst for _, dst in physical_edge_pairs], dtype=torch.long)
        degree.index_add_(0, physical_src, torch.ones(physical_src.numel(), dtype=torch.float32))
        degree.index_add_(0, physical_dst, torch.ones(physical_dst.numel(), dtype=torch.float32))

    xy = np.asarray([[infos[node]["x"], infos[node]["y"]] for node in node_names], dtype=np.float64)
    geometry = span_coordinate_encoding(xy)
    supply_nodes = [source["n_pos"] for source in voltage_sources if source["n_neg"] == "0"]
    supply_nodes.extend(source["n_neg"] for source in voltage_sources if source["n_pos"] == "0")
    supplies = np.asarray([node_to_idx[n] for n in supply_nodes], dtype=np.int64)
    elec_pe = nearest_supply_resistances(len(node_names), edge_index[:, kcl_edge_mask].numpy(),
        edge_resistance[kcl_edge_mask].numpy().astype(np.float64), supplies, k=3)
    node_features = []
    node_targets = []
    node_current_tensor = []
    for node in node_names:
        info = infos[node]
        idx = node_to_idx[node]
        # Use only the known netlist current injection as an input.
        node_current_value = node_current_physical[node]
        node_features.append(
            [
                node_current_value,
                float(info["layer"]),
                *geometry[idx].tolist(),
                *elec_pe[idx].tolist(),
                float(degree[idx]),
            ]
        )
        node_targets.append([node_ir_drop[node]])
        node_current_tensor.append([node_current_physical[node]])

    x = torch.tensor(node_features, dtype=torch.float32)
    edge_attr = edge_attr_raw

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor(node_targets, dtype=torch.float32),
        edge_y=edge_y,
        edge_resistance=edge_resistance,
        edge_length=edge_length,
        edge_current=edge_current,
        edge_direction=edge_direction,
        node_current=torch.tensor(node_current_tensor, dtype=torch.float32),
        source_node_mask=torch.tensor([node in set(supply_nodes) for node in node_names], dtype=torch.bool),
        kcl_edge_mask=kcl_edge_mask,
        edge_attr_raw=edge_attr_raw,
        num_nodes=len(node_names),
    )
    data.node_names = node_names
    data.pos = torch.tensor(xy, dtype=torch.float32)
    data.design_name = design_name
    data.source_voltage = torch.tensor([float(source_voltage)], dtype=torch.float32)
    data.stress_scale = torch.tensor([float(stress_scale)], dtype=torch.float32)
    data.edge_feature_names = list(EDGE_FEATURES)
    data.node_feature_names = list(BASE_NODE_FEATURES)
    data.geo_normalization = "per_design_span_to_2pi"
    return data

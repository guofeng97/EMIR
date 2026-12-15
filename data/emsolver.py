import math
import re
import time
from collections import defaultdict

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve


DEFAULT_WIDTH = 1.0

E_CHARGE = 1.602176634e-19
Z_STAR = -1.0
OMEGA_ATOMIC_VOL = 1.182e-29
C_EM = (E_CHARGE * Z_STAR) / OMEGA_ATOMIC_VOL

NODE_RE = re.compile(r"^n(?P<net>\d+)_m(?P<layer>\d+)_(?P<x>-?\d+(?:\.\d+)?)_(?P<y>-?\d+(?:\.\d+)?)$")
SCALE_SUFFIX = {
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "meg": 1e6,
    "g": 1e9,
    "t": 1e12,
}


def parse_number(value):
    text = str(value).strip().lower()
    try:
        return float(text)
    except ValueError:
        pass

    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)([a-z]+)", text)
    if not match:
        raise ValueError(f"Cannot parse numeric value: {value}")
    base, suffix = match.groups()
    if suffix not in SCALE_SUFFIX:
        raise ValueError(f"Unknown scale suffix '{suffix}' in value: {value}")
    return float(base) * SCALE_SUFFIX[suffix]


def extract_coords(node_name):
    parsed = parse_node_name(node_name)
    if parsed is None:
        return None
    return parsed["x"], parsed["y"]


def parse_node_name(node_name):
    match = NODE_RE.match(node_name)
    if not match:
        return None
    return {
        "net": int(match.group("net")),
        "layer": int(match.group("layer")),
        "x": float(match.group("x")),
        "y": float(match.group("y")),
    }


def resistor_layer(resistor):
    p1 = parse_node_name(resistor["n1"])
    p2 = parse_node_name(resistor["n2"])
    if p1 is None and p2 is None:
        return None
    if p1 is None:
        return p2["layer"]
    if p2 is None:
        return p1["layer"]
    return int(round((p1["layer"] + p2["layer"]) / 2.0))


def _length_from_nodes(n1, n2, default_length=1.0):
    c1 = extract_coords(n1)
    c2 = extract_coords(n2)
    if c1 is None or c2 is None:
        return float(default_length)
    length = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
    return float(length if length > 0 else default_length)


def parse_netlist(file_path, metal_layers=None, default_width=DEFAULT_WIDTH):
    """
    Parse a SPICE-like power-grid netlist. If metal_layers is provided, only
    resistors whose endpoint metal layer matches the set are returned; sources
    are always retained because they are useful for node features.
    """
    if metal_layers is not None:
        metal_layers = {int(layer) for layer in metal_layers}

    resistors = []
    current_sources = []
    voltage_sources = []
    nodes = set(["0"])
    node_coords = {"0": None}

    with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith(("*", "#", ".")):
                continue

            parts = line.split()
            if len(parts) < 4:
                continue

            name, node1, node2 = parts[0], parts[1], parts[2]
            component_type = name[0].upper()
            for node in (node1, node2):
                nodes.add(node)
                node_coords.setdefault(node, extract_coords(node))

            try:
                value = parse_number(parts[3])
            except ValueError:
                continue

            if component_type == "R":
                if value <= 0:
                    continue
                layer = resistor_layer({"n1": node1, "n2": node2})
                if metal_layers is not None and layer not in metal_layers:
                    continue
                resistors.append(
                    {
                        "name": name,
                        "n1": node1,
                        "n2": node2,
                        "R": float(value),
                        "L": _length_from_nodes(node1, node2),
                        "W": float(default_width),
                        "layer": layer if layer is not None else -1,
                        "line": line_number,
                    }
                )
            elif component_type == "I":
                current_sources.append({"name": name, "n1": node1, "n2": node2, "I": float(value), "line": line_number})
            elif component_type == "V":
                voltage_sources.append(
                    {"name": name, "n_pos": node1, "n_neg": node2, "V": float(value), "line": line_number}
                )

    resistor_nodes = set()
    for resistor in resistors:
        resistor_nodes.add(resistor["n1"])
        resistor_nodes.add(resistor["n2"])
    source_nodes = set()
    for source in current_sources:
        source_nodes.add(source["n1"])
        source_nodes.add(source["n2"])
    for source in voltage_sources:
        source_nodes.add(source["n_pos"])
        source_nodes.add(source["n_neg"])
    all_nodes = sorted((resistor_nodes | source_nodes | {"0"}))

    return resistors, current_sources, voltage_sources, all_nodes, node_coords


def source_maps(current_sources, voltage_sources):
    current_by_node = defaultdict(float)
    voltage_by_node = {}

    for source in current_sources:
        n1, n2, current = source["n1"], source["n2"], source["I"]
        if n1 != "0":
            current_by_node[n1] += current
        if n2 != "0":
            current_by_node[n2] -= current

    for source in voltage_sources:
        if source["n_neg"] == "0":
            voltage_by_node[source["n_pos"]] = source["V"]
        elif source["n_pos"] == "0":
            voltage_by_node[source["n_neg"]] = -source["V"]

    return dict(current_by_node), voltage_by_node


def dc_analysis(resistors, current_sources, voltage_sources, all_nodes):
    """Sparse MNA DC analysis. Prefer known IR-drop labels for large datasets."""
    non_ground_nodes = [node for node in all_nodes if node != "0"]
    node_to_idx = {node: i for i, node in enumerate(non_ground_nodes)}
    num_n = len(non_ground_nodes)
    num_v = len(voltage_sources)

    if num_n == 0 and num_v == 0:
        return {"0": 0.0}

    data, row_indices, col_indices = [], [], []
    rhs = np.zeros(num_n + num_v, dtype=float)

    for resistor in resistors:
        n1, n2, resistance = resistor["n1"], resistor["n2"], resistor["R"]
        conductance = 1.0 / resistance
        if n1 != "0" and n1 in node_to_idx:
            i = node_to_idx[n1]
            data.append(conductance)
            row_indices.append(i)
            col_indices.append(i)
        if n2 != "0" and n2 in node_to_idx:
            j = node_to_idx[n2]
            data.append(conductance)
            row_indices.append(j)
            col_indices.append(j)
        if n1 != "0" and n2 != "0" and n1 in node_to_idx and n2 in node_to_idx:
            i, j = node_to_idx[n1], node_to_idx[n2]
            data.extend([-conductance, -conductance])
            row_indices.extend([i, j])
            col_indices.extend([j, i])

    for source in current_sources:
        n1, n2, current = source["n1"], source["n2"], source["I"]
        if n1 != "0" and n1 in node_to_idx:
            rhs[node_to_idx[n1]] -= current
        if n2 != "0" and n2 in node_to_idx:
            rhs[node_to_idx[n2]] += current

    for offset, source in enumerate(voltage_sources):
        n_pos, n_neg, voltage = source["n_pos"], source["n_neg"], source["V"]
        source_idx = num_n + offset
        if n_pos != "0" and n_pos in node_to_idx:
            idx = node_to_idx[n_pos]
            data.extend([1.0, 1.0])
            row_indices.extend([idx, source_idx])
            col_indices.extend([source_idx, idx])
        if n_neg != "0" and n_neg in node_to_idx:
            idx = node_to_idx[n_neg]
            data.extend([-1.0, -1.0])
            row_indices.extend([idx, source_idx])
            col_indices.extend([source_idx, idx])
        rhs[source_idx] = voltage

    matrix_dim = num_n + num_v
    if not data or matrix_dim == 0:
        return None

    try:
        matrix = csc_matrix((data, (row_indices, col_indices)), shape=(matrix_dim, matrix_dim))
        start = time.time()
        solution = spsolve(matrix, rhs)
        _ = time.time() - start
    except Exception:
        return None

    if not isinstance(solution, np.ndarray) or solution.shape[0] != matrix_dim:
        return None
    if np.any(~np.isfinite(solution)):
        return None

    node_voltages = {"0": 0.0}
    for idx, node in enumerate(non_ground_nodes):
        node_voltages[node] = float(solution[idx])
    return node_voltages


def calculate_absolute_em_stress(resistors, node_voltages, all_nodes=None):
    """
    Compute absolute EM stress samples using the voltage-based steady-state
    formulation used by VBEM-style solvers. Five equidistant samples are
    produced per resistor.
    """
    if not node_voltages:
        return []

    if all_nodes is None:
        all_nodes = sorted(node_voltages)

    node_areas = {node: 0.0 for node in all_nodes}
    for resistor in resistors:
        length = float(resistor.get("L", np.nan))
        width = float(resistor.get("W", DEFAULT_WIDTH))
        if not np.isfinite(length) or not np.isfinite(width) or length <= 0 or width <= 0:
            continue
        contribution = length * width
        node_areas[resistor["n1"]] = node_areas.get(resistor["n1"], 0.0) + contribution
        node_areas[resistor["n2"]] = node_areas.get(resistor["n2"], 0.0) + contribution

    total_area = 0.5 * sum(node_areas.values())
    if total_area <= 0:
        return []

    valid_voltage_items = [(node, voltage) for node, voltage in node_voltages.items() if np.isfinite(voltage)]
    if not valid_voltage_items:
        return []

    ref_node, ref_voltage = min(valid_voltage_items, key=lambda item: item[1])
    weighted_voltage = 0.0
    for node, voltage in valid_voltage_items:
        if node == ref_node:
            continue
        weighted_voltage += node_areas.get(node, 0.0) * (voltage - ref_voltage)
    em_voltage = weighted_voltage / (2.0 * total_area)
    em_voltage_abs = em_voltage + ref_voltage

    segment_stresses = []
    for resistor in resistors:
        n1, n2, resistance = resistor["n1"], resistor["n2"], resistor["R"]
        v1 = node_voltages.get(n1)
        v2 = node_voltages.get(n2)

        if v1 is None or v2 is None or not np.isfinite(v1) or not np.isfinite(v2):
            sigma1 = sigma2 = current = voltage_drop = np.nan
            stress_samples = [np.nan] * 5
        else:
            voltage_drop = v1 - v2
            current = voltage_drop / resistance if resistance > 0 else np.nan
            sigma1 = C_EM * (em_voltage_abs - v1)
            sigma2 = C_EM * (em_voltage_abs - v2)
            stress_samples = [sigma1 + (idx / 4.0) * (sigma2 - sigma1) for idx in range(5)]

        segment_stresses.append(
            {
                "name": resistor.get("name"),
                "line": resistor.get("line"),
                "node1": n1,
                "node2": n2,
                "resistance_Ohms": resistance,
                "length": resistor.get("L", np.nan),
                "width": resistor.get("W", DEFAULT_WIDTH),
                "current_Amps": current,
                "voltage_drop_Volts": voltage_drop,
                "stress_abs_node1_Pa": sigma1,
                "stress_abs_node2_Pa": sigma2,
                "stress_samples_abs_Pascals": stress_samples,
            }
        )

    return segment_stresses

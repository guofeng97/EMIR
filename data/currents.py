"""Netlist-only branch currents from sparse direct analysis."""
import hashlib

import json

import time

from pathlib import Path

import numpy as np

import torch

from scipy.sparse import csr_matrix

from scipy.sparse.csgraph import connected_components

from data import emsolver

def strict_netlist(path):
    """Validate the supported R/I/V netlist syntax."""
    path = Path(path)
    names, counts, ended = set(), {'R': 0, 'I': 0, 'V': 0}, False
    for number, original in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        text = original.strip()
        if not text or text.startswith(('*', '#')):
            continue
        parts = text.split()
        if ended:
            raise ValueError(f'Unexpected statement after .end at line {number}')
        if text.startswith('.'):
            if len(parts) != 1 or parts[0].lower() not in {'.op', '.end'}:
                raise ValueError(f'Unsupported netlist directive at line {number}: {parts[0]}')
            ended = parts[0].lower() == '.end'
            continue
        if len(parts) != 4 or parts[0][0].upper() not in counts:
            raise ValueError(f'Unsupported component, parameter or continuation at line {number}')
        name = parts[0].lower()
        if name in names:
            raise ValueError(f'Duplicate component name at line {number}')
        names.add(name)
        value = emsolver.parse_number(parts[3])
        if not np.isfinite(value) or (parts[0][0].upper() == 'R' and value <= 0):
            raise ValueError(f'Invalid component value at line {number}')
        counts[parts[0][0].upper()] += 1
    parsed = emsolver.parse_netlist(path)
    if [len(items) for items in parsed[:3]] != [counts[k] for k in ['R', 'I', 'V']]:
        raise ValueError('The netlist parser silently dropped a supported component')
    return parsed

def independent_dc_voltages(path, expected_supply_voltage=1.1):
    """Return direct-MNA voltages plus provenance, using only a .sp netlist."""
    started = time.perf_counter()
    path = Path(path)
    resistors, currents, sources, nodes, _ = strict_netlist(path)
    injection, known = emsolver.source_maps(currents, sources)
    if not known or len(known) != len(sources):
        raise ValueError('Expected distinct known sources connected directly to ground')
    if any(source['n_pos'] != '0' and source['n_neg'] != '0' for source in sources):
        raise ValueError('Only grounded independent supply sources are supported')
    if not all(abs(value - expected_supply_voltage) <= 1e-12 for value in known.values()):
        raise ValueError('All known supply voltages must equal the declared uniform supply voltage')
    node_index = {node: i for i, node in enumerate(nodes)}
    src = np.asarray([node_index[r['n1']] for r in resistors], dtype=np.int64)
    dst = np.asarray([node_index[r['n2']] for r in resistors], dtype=np.int64)
    adjacency = csr_matrix((np.ones(2 * len(src)), (np.r_[src, dst], np.r_[dst, src])), shape=(len(nodes), len(nodes)))
    component_count, component = connected_components(adjacency, directed=False)
    anchored_components = {int(component[node_index[node]]) for node in ['0', *known]}
    floating = np.asarray([int(value) not in anchored_components for value in component])
    for node, is_floating in zip(nodes, floating):
        if is_floating and injection.get(node, 0.) != 0.:
            raise ValueError(f'Floating source-free component has nonzero known injection: {node}')
    floating_nodes = {node for node, mask in zip(nodes, floating) if mask}
    active_nodes = [node for node in nodes if node not in floating_nodes]
    active_resistors = [r for r in resistors if r['n1'] not in floating_nodes and r['n2'] not in floating_nodes]
    # Equivalent net injections preserve every original source contribution;
    # dropping a zero-net floating component cannot alter anchored injections.
    active_currents = [{'name': f'independent_net_{i}', 'n1': node, 'n2': '0', 'I': value}
                       for i, (node, value) in enumerate(injection.items())
                       if node not in floating_nodes and value != 0.]
    solved = emsolver.dc_analysis(active_resistors, active_currents, sources, active_nodes)
    if solved is None or set(active_nodes) - set(solved) or not np.isfinite(list(solved.values())).all():
        raise RuntimeError('Independent sparse direct MNA failed; no solver fallback is permitted')
    voltages = dict(solved)
    voltages.update({node: float(expected_supply_voltage) for node in floating_nodes})
    residual = {node: float(injection.get(node, 0.)) for node in nodes if node != '0'}
    for resistor in resistors:
        current = (voltages[resistor['n1']] - voltages[resistor['n2']]) / resistor['R']
        if resistor['n1'] != '0':
            residual[resistor['n1']] += current
        if resistor['n2'] != '0':
            residual[resistor['n2']] -= current
    internal = np.asarray([value for node, value in residual.items() if node not in known])
    source_error = max(abs(voltages[node] - value) for node, value in known.items())
    max_kcl = float(abs(internal).max()) if len(internal) else 0.
    if max_kcl > 1e-8 or source_error > 1e-9:
        raise RuntimeError('Independent direct MNA failed the KCL/source-voltage residual check')
    metadata = {
        'edge_current_provenance': 'netlist_dc_direct', 'algorithm': 'scipy_sparse_mna_spsolve',
        'source_netlist_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'labels_used': False, 'node_voltage_labels_used': False, 'noniterative': True,
        'iteration_solver': False, 'solver_iterations': 0, 'solver_fallback': False,
        'uniform_supply_voltage_V': float(expected_supply_voltage), 'source_voltages_uniform': True,
        'supply_count': len(known), 'netlist_nodes_including_ground': len(nodes),
        'resistor_count': len(resistors), 'current_source_count': len(currents),
        'connected_components_including_ground': int(component_count),
        'floating_zero_injection_nodes': int(floating.sum()),
        'floating_gauge_policy': 'Known uniform supply voltage; all physical currents in these components are zero',
        'kcl_non_source_max_abs_A': max_kcl,
        'kcl_non_source_rmse_A': float(np.sqrt(np.square(internal).mean())) if len(internal) else 0.,
        'source_voltage_max_abs_residual_V': float(source_error),
        'strict_parser': True, 'elapsed_seconds': float(time.perf_counter() - started),
    }
    return voltages, resistors, known, metadata


def with_independent_currents(graph, netlist):
    """Clone the graph and replace IE/CE only; targets and node order persist."""
    voltage, resistors, known, metadata = independent_dc_voltages(netlist)
    names = list(graph.node_names)
    if set(names) != set(voltage) - {'0'}:
        raise ValueError('Original graph nodes do not exactly match the independent netlist nodes')
    expected_source = np.asarray([name in known for name in names])
    if not np.array_equal(graph.source_node_mask.cpu().numpy(), expected_source):
        raise ValueError('Original graph source membership differs from the netlist')
    if abs(float(graph.source_voltage.reshape(-1)[0]) - 1.1) > 1e-6:
        raise ValueError('Original graph source-voltage metadata is not 1.1 V')
    edges = graph.edge_index.cpu().numpy()
    physical = np.flatnonzero(graph.kcl_edge_mask.cpu().numpy())
    raw = graph.edge_attr_raw.cpu().numpy()
    if len(physical) != len(resistors) or raw.shape != (edges.shape[1], 5):
        raise ValueError('Original physical edge count differs from the netlist resistor count')
    if hasattr(graph, 'edge_resistance') and not np.array_equal(graph.edge_resistance.cpu().numpy().reshape(-1), raw[:, 0]):
        raise ValueError('Original edge resistance fields disagree')
    if not torch.equal(graph.edge_attr[:, [0, 2, 3]], graph.edge_attr_raw[:, [0, 2, 3]]):
        raise ValueError('Start from original unnormalized edge inputs')
    signed = np.zeros(edges.shape[1], dtype=np.float64)
    assigned = np.zeros(edges.shape[1], dtype=bool)
    for j, (index, resistor) in enumerate(zip(physical, resistors)):
        first, second = names[edges[0, index]], names[edges[1, index]]
        if {first, second} != {resistor['n1'], resistor['n2']} or not np.isclose(raw[index, 0], resistor['R'], rtol=1e-6, atol=1e-10):
            raise ValueError(f'Original physical resistor order/endpoints/R differs at resistor {j}')
        signed[index] = (voltage[first] - voltage[second]) / resistor['R']
        assigned[index] = True
        next_index = int(physical[j + 1]) if j + 1 < len(physical) else edges.shape[1]
        if next_index - index == 2:
            reverse = index + 1
            if not np.array_equal(edges[:, reverse], edges[::-1, index]) or not np.isclose(raw[reverse, 0], resistor['R'], rtol=1e-6, atol=1e-10):
                raise ValueError('The copied reverse edge does not match its physical resistor')
            signed[reverse] = -signed[index]
            assigned[reverse] = True
        elif next_index - index != 1:
            raise ValueError('Unexpected bidirectional edge layout')
    if not assigned.all():
        raise ValueError('Some original edge rows were not matched to netlist resistors')
    result = graph.clone()
    updated = graph.edge_attr_raw.clone()
    updated[:, 1] = torch.from_numpy(abs(signed)).to(updated.dtype)
    direction = torch.from_numpy(np.where(signed < 0, -1., 1.)).to(updated.dtype)
    updated[:, 4] = direction
    result.edge_attr_raw = updated
    result.edge_attr = updated.clone()
    result.edge_current = torch.from_numpy(signed).to(graph.edge_current.dtype)
    result.edge_direction = direction.to(graph.edge_direction.dtype)
    result.edge_current_provenance = 'netlist_dc_direct'
    metadata.update(graph_nodes=len(names), graph_edges=edges.shape[1],
                    original_node_voltage_role='Retained existing target/diagnostic metadata only; never read for independent IE',
                    physical_edge_order_endpoints_resistance_verified=True,
                    source_membership_verified=True)
    result.edge_current_metadata = json.dumps(metadata, sort_keys=True)
    for key in ('normalized_node_features', 'normalized_edge_features', 'edge_decoder_context'):
        if key in result:
            del result[key]
    return result, metadata


def orient_by_independent_current(graph):
    """Clone a bidirectional graph into a label-independent DC-current frame."""
    metadata = json.loads(getattr(graph, 'edge_current_metadata', '{}'))
    if (metadata.get('edge_current_provenance') != 'netlist_dc_direct'
            or metadata.get('algorithm') != 'scipy_sparse_mna_spsolve'
            or metadata.get('labels_used') is not False):
        raise ValueError('Independent-current source metadata is required')
    edge_count = graph.edge_index.shape[1]
    if edge_count % 2 or graph.edge_attr_raw.shape != (edge_count, 5):
        raise ValueError('Expected the original five-column bidirectional physical edge layout')
    physical = torch.arange(0, edge_count, 2)
    reverse = physical + 1
    if (not torch.equal(graph.kcl_edge_mask.nonzero().reshape(-1), physical)
            or not torch.equal(graph.edge_index[:, reverse], graph.edge_index[:, physical].flip(0))):
        raise ValueError('Each physical edge must be followed immediately by its reverse')
    if (not torch.equal(graph.edge_attr_raw[physical][:, [0, 2, 3]],
                        graph.edge_attr_raw[reverse][:, [0, 2, 3]])
            or not torch.equal(graph.edge_y[reverse], graph.edge_y[physical].flip(-1))):
        raise ValueError('Reverse-edge resources and oriented target samples must agree')
    signed = graph.edge_current.reshape(-1)
    if (not torch.isfinite(signed).all() or not torch.equal(signed[reverse], -signed[physical])
            or not torch.equal(graph.edge_attr_raw[:, 1], signed.abs())):
        raise ValueError('Independent signed-current and magnitude fields disagree')
    current = signed[physical]
    first, second = graph.edge_index[:, physical]
    zero = current == 0.
    negative = current < 0.
    zero_reverse = zero & (first > second)
    swap = negative | zero_reverse
    swap_rows = torch.stack([physical[swap], reverse[swap]], dim=1).reshape(-1)
    result = graph.clone()
    result.edge_index[:, swap_rows] = result.edge_index[:, swap_rows].flip(0)
    result.edge_y[swap_rows] = result.edge_y[swap_rows].flip(-1)
    updated = graph.edge_attr_raw.clone()
    updated[:, 1] = signed.abs()
    updated[physical, 4] = 1.
    updated[reverse, 4] = -1.
    result.edge_attr_raw = updated
    result.edge_attr = updated.clone()
    result.edge_current = torch.empty_like(graph.edge_current)
    result.edge_current.reshape(-1)[physical] = current.abs()
    result.edge_current.reshape(-1)[reverse] = -current.abs()
    result.edge_direction = updated[:, 4].to(graph.edge_direction.dtype)
    result.edge_frame_provenance = 'netlist_dc_current_direction'
    result.edge_frame_metadata = json.dumps({
        'primary_rule': 'Follow independently computed signed DC current; exact-zero tie uses ascending node ID',
        'reverse_rule': 'Reverse edge immediately follows; CE=-1, including zero-current rows',
        'primary_CE': 1, 'reverse_CE': -1, 'orientation_uses_labels': False,
        'target_sample_order_updated_only_after_input_orientation': True,
        'physical_row_order_retained': True, 'node_order_retained': True,
    }, sort_keys=True)
    metadata.update(edge_frame_provenance=result.edge_frame_provenance,
                    edge_orientation_uses_labels=False,
                    primary_edges_follow_independent_current=True,
                    exact_zero_current_tie='ascending node ID',
                    reverse_edges_have_opposite_CE=True)
    result.edge_current_metadata = json.dumps(metadata, sort_keys=True)
    for key in ('normalized_node_features', 'normalized_edge_features', 'node_decoder_context',
                'edge_decoder_context', 'edge_neighbor_index'):
        if key in result:
            del result[key]
    if (not torch.equal(result.edge_current[physical], current.abs())
            or not torch.equal(result.edge_index[:, reverse], result.edge_index[:, physical].flip(0))
            or not torch.equal(result.edge_y[reverse], result.edge_y[physical].flip(-1))):
        raise RuntimeError('DC-current frame construction failed consistency checks')
    for key in ('x', 'node_current', 'pos', 'edge_resistance', 'edge_length', 'kcl_edge_mask'):
        if key in graph and not torch.equal(graph[key], result[key]):
            raise RuntimeError(f'Frame construction changed an invariant field: {key}')
    report = {'physical_edges': len(physical), 'negative_primary_edges_reversed': int(negative.sum()),
              'exact_zero_primary_edges': int(zero.sum()),
              'exact_zero_edges_reversed_for_node_id_tie': int(zero_reverse.sum()),
              'positive_primary_edges_retained_even_if_descending_node_id': int(((current > 0) & (first > second)).sum()),
              'primary_CE_all_positive': bool((result.edge_direction[physical] == 1).all()),
              'reverse_CE_all_negative': bool((result.edge_direction[reverse] == -1).all()),
              'node_fields_and_physical_resources_unchanged': True,
              'edge_frame_uses_labels': False}
    return result, report

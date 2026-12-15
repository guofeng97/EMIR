import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from datasets.build_dataset import build_dataset
from models.build_model import build_model
from utils.em_transforms import decode_em_prediction_from_config
from utils.ir_transforms import decode_ir_prediction_from_config
from utils.iccad_grid import load_ir_grid, prediction_to_ir_grid


def rmse(pred, target):
    return torch.sqrt(F.mse_loss(pred, target)).item()


def relative_error_percent(pred, target, eps=1.0e-12):
    return (torch.abs(pred - target) / (torch.abs(target) + eps)).mean().mul(100.0).item()


def mean_error_rate_percent(pred, target, full_stress_range=500.0):
    """Return RMSE as a percentage of the configured stress range."""
    if full_stress_range <= 0:
        raise ValueError("full_stress_range must be positive.")
    return rmse(pred, target) / float(full_stress_range) * 100.0


def pearson_cc(pred, target, eps=1.0e-12):
    pred = pred.flatten().float()
    target = target.flatten().float()
    pred = pred - pred.mean()
    target = target - target.mean()
    return ((pred * target).sum() / (pred.norm() * target.norm() + eps)).item()


def hotspot_f1(pred, target, hotspot_ratio=0.9, eps=1.0e-12):
    pred = pred.flatten()
    target = target.flatten()
    threshold = hotspot_ratio * target.max()
    pred_hot = pred >= threshold
    target_hot = target >= threshold
    tp = (pred_hot & target_hot).sum().float()
    fp = (pred_hot & ~target_hot).sum().float()
    fn = (~pred_hot & target_hot).sum().float()
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return (2.0 * precision * recall / (precision + recall + eps)).item()


def r2_score(pred, target, eps=1.0e-12):
    pred = pred.flatten().float()
    target = target.flatten().float()
    sse = torch.sum((pred - target).pow(2))
    sst = torch.sum((target - target.mean()).pow(2))
    return (1.0 - sse / (sst + eps)).item()


def r2_score_uniform_outputs(pred, target):
    """Mean of the five per-sampling-position R2 values (diagnostic only)."""
    if pred.ndim < 2 or pred.size(-1) == 1:
        return r2_score(pred, target)
    return sum(r2_score(pred[:, index], target[:, index]) for index in range(pred.size(-1))) / pred.size(-1)


def compute_ir_metrics(node_pred, node_target):
    node_pred = node_pred.float()
    node_target = node_target.float()
    node_abs = torch.abs(node_pred - node_target)
    ir_mae = F.l1_loss(node_pred, node_target).item()
    return {
        "ir_mse": F.mse_loss(node_pred, node_target).item(),
        "ir_rmse": rmse(node_pred, node_target),
        "ir_mae": ir_mae,
        "ir_mae_x1e4V": ir_mae * 1.0e4,
        "ir_relative_error_pct": relative_error_percent(node_pred, node_target),
        "ir_f1": hotspot_f1(node_pred, node_target),
        "ir_cc": pearson_cc(node_pred, node_target),
        "ir_mirde": torch.abs(node_pred.max() - node_target.max()).item(),
        "ir_mirde_x1e4V": torch.abs(node_pred.max() - node_target.max()).item() * 1.0e4,
        "ir_max_abs_error": node_abs.max().item(),
        "ir_mean_bias_V_diagnostic": (node_pred.mean() - node_target.mean()).item(),
        "ir_pred_mean_V_diagnostic": node_pred.mean().item(),
        "ir_target_mean_V_diagnostic": node_target.mean().item(),
        "ir_pred_std_V_diagnostic": node_pred.std(unbiased=False).item(),
        "ir_target_std_V_diagnostic": node_target.std(unbiased=False).item(),
    }


def compute_em_metrics(edge_pred, edge_target, full_stress_range=500.0):
    edge_pred = edge_pred.float()
    edge_target = edge_target.float()
    em_rmse = rmse(edge_pred, edge_target)
    em_cc = pearson_cc(edge_pred, edge_target)
    return {
        "em_mse": F.mse_loss(edge_pred, edge_target).item(),
        "em_rmse": em_rmse,
        "em_rmse_x1e6Pa": em_rmse,
        "em_mae": F.l1_loss(edge_pred, edge_target).item(),
        "em_mape_diagnostic_pct": relative_error_percent(edge_pred, edge_target),
        "em_mer_pct": mean_error_rate_percent(edge_pred, edge_target, full_stress_range),
        "em_full_stress_range_x1e6Pa": float(full_stress_range),
        "em_r2": r2_score(edge_pred, edge_target),
        # Correlation-squared is retained as a scale-invariant diagnostic.
        "em_r2_pearson_squared_diagnostic": em_cc * em_cc,
        "em_r2_uniform_5pt_diagnostic": r2_score_uniform_outputs(edge_pred, edge_target),
    }


def compute_metrics(
    node_pred,
    node_target,
    edge_pred,
    edge_target,
    runtime_s,
    design_count,
    em_full_stress_range=500.0,
):
    metrics = compute_ir_metrics(node_pred, node_target)
    metrics.update(compute_em_metrics(edge_pred, edge_target, em_full_stress_range))
    metrics.update({
        "runtime_s_total": runtime_s,
        "runtime_s_per_design": runtime_s / max(design_count, 1),
    })
    return metrics


def _design_name(graph_data, fallback):
    value = getattr(graph_data, "design_name", fallback)
    if isinstance(value, (list, tuple)):
        value = value[0] if value else fallback
    return str(value)


def _metal_layer_values(graph_data):
    if not hasattr(graph_data, "x"):
        raise ValueError("Grid evaluation requires node features containing metal layer C_M.")
    names = getattr(graph_data, "node_feature_names", None)
    if isinstance(names, (list, tuple)) and len(names) == 1 and isinstance(names[0], (list, tuple)):
        names = names[0]
    if isinstance(names, (list, tuple)):
        for index, name in enumerate(names):
            if str(name).startswith("C_M_") or str(name) in {"C_M", "metal_layer"}:
                return graph_data.x[:, index]
    # Fallbacks for compact and standard feature layouts.
    if graph_data.x.size(-1) in {9, 11}:
        return graph_data.x[:, 1]
    if graph_data.x.size(-1) >= 3:
        return graph_data.x[:, 2]
    raise ValueError("Grid evaluation could not locate metal layer C_M.")


def _bottom_layer_mask(graph_data):
    layer = _metal_layer_values(graph_data)
    return torch.isclose(layer, layer.min(), rtol=0.0, atol=1.0e-6)


def _macro_average(per_design):
    if not per_design:
        return {}
    numeric_keys = [
        key
        for key, value in next(iter(per_design.values())).items()
        if isinstance(value, (int, float))
    ]
    return {
        key: sum(values[key] for values in per_design.values()) / len(per_design)
        for key in numeric_keys
    }


@torch.no_grad()
def evaluate_model(model, dataset, device, use_physical_edge_labels=False, config=None):
    model.eval()
    config = config or {}
    all_node_preds = []
    all_node_labels = []
    all_edge_preds = []
    all_edge_labels = []
    runtime_s = 0.0
    design_count = 0
    per_design = {}
    per_design_ir_grid = {}
    per_design_em_edge = {}
    em_full_stress_range = float(config.get("em_full_stress_range_x1e6Pa", 500.0))

    for graph_data, targets, _ in tqdm(dataset, desc="Evaluating"):
        graph_data = graph_data.to(device)
        node_target, edge_target = targets[0].to(device), targets[1].to(device)
        start = time.perf_counter()
        node_pred, edge_pred = model(graph_data)
        node_pred = decode_ir_prediction_from_config(node_pred, config)
        edge_pred = decode_em_prediction_from_config(edge_pred, config)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        runtime_s += elapsed
        graph_count = int(getattr(graph_data, "num_graphs", 1))
        if graph_count != 1:
            raise ValueError("Per-design macro evaluation requires batch_size=1.")
        design_count += graph_count

        if use_physical_edge_labels and hasattr(graph_data, "kcl_edge_mask"):
            edge_mask = graph_data.kcl_edge_mask.bool()
            edge_pred = edge_pred[edge_mask]
            edge_target = edge_target[edge_mask]

        design = _design_name(graph_data, f"design_{design_count}")
        per_design[design] = compute_metrics(
            node_pred,
            node_target,
            edge_pred,
            edge_target,
            runtime_s=elapsed,
            design_count=1,
            em_full_stress_range=em_full_stress_range,
        )
        bottom_mask = _bottom_layer_mask(graph_data)
        if config.get("grid_ir_evaluation", True) and config.get("data_dir"):
            raw_grid = load_ir_grid(config["data_dir"], design).to(device=device, dtype=node_pred.dtype)
            pred_grid = prediction_to_ir_grid(
                node_pred,
                graph_data.pos,
                _metal_layer_values(graph_data),
                raw_grid.shape,
            )
            per_design_ir_grid[design] = compute_ir_metrics(pred_grid, raw_grid)
        else:
            per_design_ir_grid[design] = compute_ir_metrics(node_pred[bottom_mask], node_target[bottom_mask])
        per_design_em_edge[design] = compute_em_metrics(edge_pred, edge_target, em_full_stress_range)

        all_node_preds.append(node_pred.detach().cpu())
        all_node_labels.append(node_target.detach().cpu())
        all_edge_preds.append(edge_pred.detach().cpu())
        all_edge_labels.append(edge_target.detach().cpu())

    node_preds = torch.cat(all_node_preds, dim=0)
    node_labels = torch.cat(all_node_labels, dim=0)
    edge_preds = torch.cat(all_edge_preds, dim=0)
    edge_labels = torch.cat(all_edge_labels, dim=0)
    micro = compute_metrics(
        node_preds,
        node_labels,
        edge_preds,
        edge_labels,
        runtime_s,
        design_count,
        em_full_stress_range=em_full_stress_range,
    )
    macro = _macro_average(per_design)
    macro["runtime_s_total"] = runtime_s
    macro["runtime_s_per_design"] = runtime_s / max(design_count, 1)
    macro["aggregation"] = "macro_average_over_designs"
    macro["design_count"] = design_count
    macro["per_design"] = per_design
    macro["micro_all_nodes"] = micro
    macro["ir_grid_metrics"] = {
        **_macro_average(per_design_ir_grid),
        "scope": "bottom_layer_ir_drop_grid" if config.get("grid_ir_evaluation", True) and config.get("data_dir") else "lowest_metal_layer_nodes",
        "aggregation": "macro_average_over_designs",
        "per_design": per_design_ir_grid,
    }
    # Pool physical-edge stress samples before computing the aggregate metrics.
    em_edge_micro = compute_em_metrics(edge_preds, edge_labels, em_full_stress_range)
    macro["em_edge_metrics"] = {
        **em_edge_micro,
        "scope": "all_physical_edges_five_stress_samples",
        "aggregation": "micro_over_all_edge_sample_points",
        "macro_over_designs": _macro_average(per_design_em_edge),
        "per_design": per_design_em_edge,
    }
    return macro


def build_metrics_report(metrics, config=None):
    """Report equal-design task scores and retain pooled diagnostics."""
    ir_grid = metrics["ir_grid_metrics"]
    em_edge = metrics["em_edge_metrics"]
    diagnostics = {
        key: value
        for key, value in metrics.items()
        if key not in {"ir_grid_metrics", "em_edge_metrics"}
    }
    report = {
        "ir_mae_x1e4V": ir_grid["ir_mae_x1e4V"],
        "ir_f1": ir_grid["ir_f1"],
        "ir_cc": ir_grid["ir_cc"],
        "ir_mirde_x1e4V": ir_grid["ir_mirde_x1e4V"],
        "em_rmse_x1e6Pa": em_edge["macro_over_designs"]["em_rmse_x1e6Pa"],
        "em_mer_pct": em_edge["macro_over_designs"]["em_mer_pct"],
        "em_r2": em_edge["macro_over_designs"]["em_r2"],
        "all_node_ir_metrics": {
            key: value for key, value in metrics.items()
            if key.startswith("ir_") and isinstance(value, (int, float))
        },
        "design_macro_em_metrics": em_edge.get("macro_over_designs", {}),
        "ir_grid_metrics": ir_grid,
        "em_edge_metrics": em_edge,
        "diagnostics": diagnostics,
    }
    if config and config.get("evaluation_protocol"):
        report["evaluation_protocol"] = config["evaluation_protocol"]
    return report


def parse_device(args):
    if args.cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    if args.gpu is None:
        return torch.device("cuda")
    gpu = args.gpu.split(":", 1)[1] if isinstance(args.gpu, str) and args.gpu.startswith("cuda:") else args.gpu
    return torch.device("cuda", int(gpu))


def main():
    parser = argparse.ArgumentParser(description="Evaluate GEMIR")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--mode", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-json", "--output_json", dest="output_json", default=None)
    args = parser.parse_args()
    with open(args.config, "rt") as handle:
        arg_dict = json.load(handle)
    arg_dict["mode"] = args.mode
    torch.set_float32_matmul_precision(arg_dict.get("matmul_precision", "highest"))

    device = parse_device(args)
    print(f"Using device {device}")
    print(f"Loading {args.mode} dataset...")
    test_dataset = build_dataset(arg_dict)

    print("Building model...")
    model = build_model(arg_dict).to(device)
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)

    print("Evaluating model...")
    metrics = evaluate_model(
        model,
        test_dataset,
        device,
        use_physical_edge_labels=arg_dict.get("use_physical_edge_labels", False),
        config=arg_dict,
    )

    ir_grid = metrics.get("ir_grid_metrics", {})
    em_edge = metrics.get("em_edge_metrics", {})
    if ir_grid and em_edge:
        print("\n===== Task Metrics =====")
        print(
            f"IR: MAE={ir_grid['ir_mae_x1e4V']:.6f} x1e-4V, "
            f"F1={ir_grid['ir_f1']:.6f}, CC={ir_grid['ir_cc']:.6f}, "
            f"MIRDE={ir_grid['ir_mirde_x1e4V']:.6f} x1e-4V"
        )
        print(
            f"EM: RMSE={em_edge['macro_over_designs']['em_rmse_x1e6Pa']:.6f} x1e6Pa, "
            f"MER={em_edge['macro_over_designs']['em_mer_pct']:.6f}%, R2={em_edge['macro_over_designs']['em_r2']:.6f}"
        )
        print(
            f"All-node IR (design macro): MAE={metrics['ir_mae_x1e4V']:.6f} x1e-4V, "
            f"CC={metrics['ir_cc']:.6f}"
        )
        print(
            f"EM (design macro): RMSE={em_edge['macro_over_designs']['em_rmse_x1e6Pa']:.6f} x1e6Pa"
        )

    ir_per_design = ir_grid.get("per_design", {})
    em_per_design = em_edge.get("per_design", {})
    common_designs = [name for name in ir_per_design if name in em_per_design]
    if common_designs:
        print("\n===== Per-design Task Metrics =====")
        for design in common_designs:
            ir_values = ir_per_design[design]
            em_values = em_per_design[design]
            print(
                f"{design}: IR_MAE={ir_values['ir_mae_x1e4V']:.6f} x1e-4V, "
                f"EM_RMSE={em_values['em_rmse_x1e6Pa']:.6f} x1e6Pa"
            )

    output_path = args.output_json or os.path.join(os.path.dirname(args.checkpoint), "test_metrics.json")
    with open(output_path, "w") as handle:
        json.dump(build_metrics_report(metrics, arg_dict), handle, indent=4)
    print(f"\nMetrics saved to {output_path}")


if __name__ == "__main__":
    main()

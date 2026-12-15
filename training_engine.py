import json
import os
import random
from pathlib import Path
from math import cos, pi

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

from datasets.build_dataset import build_dataset
from models.build_model import build_model
from utils.logger import build_logger
import utils.losses as losses


def set_global_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _full_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_full_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # A checkpoint loaded with map_location=cuda also moves the serialized
    # CPU generator state.  PyTorch requires RNG state ByteTensors on CPU.
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _training_state(model, optimizer, scheduler, loss_fn, epoch, args, best_val_loss, target_kcl, target_pde):
    return {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "iter": int(epoch),
        "best_val_loss": float(best_val_loss),
        "loss_weights": {
            "lambda_ir": float(getattr(loss_fn, "lambda_ir", 0.0)),
            "lambda_em": float(getattr(loss_fn, "lambda_em", 0.0)),
            "target_lambda_kcl": float(target_kcl),
            "target_lambda_pde": float(target_pde),
            "ir_edge_voltage_weight": float(getattr(loss_fn, "ir_edge_voltage_weight", 0.0)),
        },
        "rng_state": _full_rng_state(),
        "args": args,
    }


def checkpoint(logger, model, optimizer, scheduler, loss_fn, epoch, save_path, args, best_val_loss, target_kcl, target_pde):
    os.makedirs(save_path, exist_ok=True)
    model_out_path = os.path.join(save_path, f"model_iters_{epoch}.pth")
    torch.save(
        _training_state(
            model, optimizer, scheduler, loss_fn, epoch, args, best_val_loss, target_kcl, target_pde
        ),
        model_out_path,
    )
    logger.info("Checkpoint saved to %s", model_out_path)


def build_loss(args):
    return losses.GEMIRLoss(
            lambda_ir=args.get("lambda_ir", 1.0),
            lambda_em=args.get("lambda_em", 1.0),
            lambda_kcl=args.get("lambda_kcl", 0.1),
            lambda_pde=args.get("lambda_pde", 0.1),
            use_kcl_current=args.get("use_kcl_current", False),
            normalize_pde_dx=args.get("normalize_pde_dx", True),
            ir_supervision_scale=args.get("ir_supervision_scale") or 1.0,
            em_supervision_scale=args.get("em_supervision_scale") or 1.0,
            ir_target_scale=args.get("ir_target_scale") or 1.0,
            em_target_scale=args.get("em_target_scale") or 1.0,
            em_loss_mode=args.get("em_loss_mode", "mse"),
            em_edge_mean_weight=float(args.get("em_edge_mean_weight", 0.0) or 0.0),
            em_slope_weight=float(args.get("em_slope_weight", 0.0) or 0.0),
            em_slope_coefficient=float(args.get("em_slope_coefficient", 13554.7939) or 13554.7939),
            em_continuity_weight=float(args.get("em_continuity_weight", 0.0) or 0.0),
            em_standardize=bool(args.get("em_standardize", False)),
            em_mean=float(args.get("em_mean", 0.0) or 0.0),
            em_std=float(args.get("em_std", 1.0) or 1.0),
            use_physical_edge_labels=bool(args.get("use_physical_edge_labels") or False),
            ir_loss_mode=args.get("ir_loss_mode", "mse"),
            ir_mae_weight=float(args.get("ir_mae_weight", 0.0) or 0.0),
            ir_mse_weight=float(args.get("ir_mse_weight", 1.0)),
            ir_log_scale=args.get("ir_log_scale") or 1.0e4,
            ir_log_eps=args.get("ir_log_eps") or 1.0e-12,
            ir_bottom_weight=float(args.get("ir_bottom_weight", 0.0) or 0.0),
            ir_design_mean_weight=float(args.get("ir_design_mean_weight", 0.0) or 0.0),
            ir_hotspot_weight=float(args.get("ir_hotspot_weight", 0.0) or 0.0),
            ir_hotspot_ratio=float(args.get("ir_hotspot_ratio", 0.9) or 0.9),
            ir_max_weight=float(args.get("ir_max_weight", 0.0) or 0.0),
            ir_shape_weight=float(args.get("ir_shape_weight", 0.0) or 0.0),
            ir_source_weight=float(args.get("ir_source_weight", 0.0) or 0.0),
            ir_edge_voltage_weight=float(args.get("ir_edge_voltage_weight", 0.0) or 0.0),
            ir_grid_weight=float(args.get("ir_grid_weight", 0.0) or 0.0),
            ir_grid_hotspot_weight=float(args.get("ir_grid_hotspot_weight", 0.0) or 0.0),
            ir_grid_hinge_weight=float(args.get("ir_grid_hinge_weight", 0.0) or 0.0),
            ir_grid_max_weight=float(args.get("ir_grid_max_weight", 0.0) or 0.0),
            physics_reduction=args.get("physics_reduction") or "sum",
            pde_use_boundary=bool(args.get("pde_use_boundary", False)),
            pde_same_layer_only=bool(args.get("pde_same_layer_only", False)),
            pde_length_scale=float(args.get("pde_length_scale", 1.0) or 1.0),
            pde_boundary_collinear_only=bool(args.get("pde_boundary_collinear_only", False)),
            pde_collinear_tolerance=float(args.get("pde_collinear_tolerance", 1.0e-4) or 1.0e-4),
        kcl_exclude_sources=bool(args.get("kcl_exclude_sources", False)),
    )


class CosineRestartLr:
    def __init__(self, base_lr, periods, restart_weights=None, min_lr=1e-7):
        self.periods = periods
        self.min_lr = min_lr
        self.restart_weights = restart_weights or [1]
        self.cumulative_periods = [sum(self.periods[: i + 1]) for i in range(len(self.periods))]
        self.base_lr = [base_lr] if isinstance(base_lr, (float, int)) else base_lr

    @staticmethod
    def annealing_cos(start, end, factor, weight=1.0):
        return end + 0.5 * weight * (start - end) * (cos(pi * factor) + 1)

    def get_position_from_periods(self, iteration):
        for idx, period in enumerate(self.cumulative_periods):
            if iteration < period:
                return idx
        return len(self.cumulative_periods) - 1

    def set_init_lr(self, optimizer):
        self.base_lr = []
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
            self.base_lr.append(group["initial_lr"])

    def get_regular_lr(self, iter_num):
        idx = self.get_position_from_periods(iter_num)
        nearest_restart = 0 if idx == 0 else self.cumulative_periods[idx - 1]
        current_period = self.periods[idx]
        alpha = min((iter_num - nearest_restart) / max(current_period, 1), 1.0)
        weight = self.restart_weights[idx] if idx < len(self.restart_weights) else 1.0
        return [self.annealing_cos(base_lr, self.min_lr, alpha, weight) for base_lr in self.base_lr]

    @staticmethod
    def set_lr(optimizer, lrs):
        for group, lr in zip(optimizer.param_groups, lrs):
            group["lr"] = lr

    def state_dict(self):
        return {
            "periods": list(self.periods),
            "min_lr": float(self.min_lr),
            "restart_weights": list(self.restart_weights),
            "base_lr": list(self.base_lr),
        }

    def load_state_dict(self, state):
        self.periods = list(state["periods"])
        self.min_lr = float(state["min_lr"])
        self.restart_weights = list(state["restart_weights"])
        self.base_lr = list(state["base_lr"])
        self.cumulative_periods = [sum(self.periods[: i + 1]) for i in range(len(self.periods))]


def parse_device(arg_dict):
    if arg_dict.get("cpu", False) or not torch.cuda.is_available():
        return torch.device("cpu")
    gpu = arg_dict.get("gpu")
    if gpu is None:
        return torch.device("cuda")
    if isinstance(gpu, str) and gpu.startswith("cuda:"):
        gpu = gpu.split(":", 1)[1]
    return torch.device("cuda", int(gpu))


def _grad_dot(grads_a, grads_b, device):
    dot = torch.zeros((), device=device)
    for grad_a, grad_b in zip(grads_a, grads_b):
        if grad_a is not None and grad_b is not None:
            dot = dot + torch.sum(grad_a * grad_b)
    return dot


def _detach_grads(grads):
    return tuple(grad.detach() if grad is not None else None for grad in grads)


def _collect_current_grads(params):
    return tuple(None if param.grad is None else param.grad.detach().clone() for param in params)


def _detach_components(components):
    return {key: value.detach() for key, value in components.items()}


def _rng_state_for_device(device):
    cpu_state = torch.get_rng_state()
    cuda_state = None
    if device.type == "cuda":
        cuda_state = torch.cuda.get_rng_state(device)
    return cpu_state, cuda_state


def _restore_rng_state(cpu_state, cuda_state, device):
    torch.set_rng_state(cpu_state)
    if cuda_state is not None and device.type == "cuda":
        torch.cuda.set_rng_state(cuda_state, device)


def _make_conflict_loss_dict(total, ir_task, em_task, components, loss_fn, dot, conflict, grad_norm):
    return {
        "total": total.item(),
        "ir_task": ir_task.item(),
        "em_task": em_task.item(),
        "l1_ir": components["l1_ir"].item(),
        "l2_em": components["l2_em"].item(),
        "l3_kcl": components["l3_kcl"].item(),
        "l4_pde": components["l4_pde"].item(),
        "l1_ir_raw": components.get("l1_ir_raw", components["l1_ir"]).item(),
        "l2_em_raw": components.get("l2_em_raw", components["l2_em"]).item(),
        "w_l1_ir": (loss_fn.lambda_ir * components["l1_ir"]).item(),
        "w_l2_em": (loss_fn.lambda_em * components["l2_em"]).item(),
        "w_l3_kcl": (loss_fn.lambda_kcl * components["l3_kcl"]).item(),
        "w_l4_pde": (loss_fn.lambda_pde * components["l4_pde"]).item(),
        "grad_dot": dot.item(),
        "conflict": float(conflict),
        "grad_norm": float(grad_norm.item()) if grad_norm is not None else 0.0,
    }


def _assign_conflict_gated_grads(model, named_params, ir_grads, em_grads, conflict):
    for (name, param), grad_ir, grad_em in zip(named_params, ir_grads, em_grads):
        if not conflict:
            grad = None
            if grad_ir is not None and grad_em is not None:
                grad = grad_ir + grad_em
            elif grad_ir is not None:
                grad = grad_ir
            elif grad_em is not None:
                grad = grad_em
        else:
            task = model.parameter_task(name) if hasattr(model, "parameter_task") else "shared"
            if task == "node":
                grad = grad_ir
            elif task == "edge":
                grad = grad_em
            else:
                raise RuntimeError(f"Unclassified parameter for Conflict-Gated update: {name}")
        if grad is not None:
            param.grad = grad.detach().clone()


def conflict_gated_step(model, optimizer, loss_fn, predictions, targets, data, grad_clip=0.0, recompute=False):
    if recompute:
        return recompute_conflict_gated_step(model, optimizer, loss_fn, targets, data, grad_clip=grad_clip)

    total, ir_task, em_task, components = loss_fn.task_losses(predictions, targets, data)
    named_params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    params = [param for _, param in named_params]

    ir_grads = _detach_grads(torch.autograd.grad(ir_task, params, retain_graph=True, allow_unused=True))
    em_grads = _detach_grads(torch.autograd.grad(em_task, params, retain_graph=False, allow_unused=True))
    dot = _grad_dot(ir_grads, em_grads, total.device)

    optimizer.zero_grad(set_to_none=True)
    conflict = dot.item() < 0.0
    _assign_conflict_gated_grads(model, named_params, ir_grads, em_grads, conflict)

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), grad_clip if grad_clip and grad_clip > 0 else float("inf"),
        error_if_nonfinite=True,
    )
    optimizer.step()
    loss_dict = _make_conflict_loss_dict(total, ir_task, em_task, components, loss_fn, dot, conflict, grad_norm)
    return total.detach(), loss_dict


def recompute_conflict_gated_step(model, optimizer, loss_fn, targets, data, grad_clip=0.0):
    named_params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    params = [param for _, param in named_params]

    cpu_state, cuda_state = _rng_state_for_device(data.x.device)
    optimizer.zero_grad(set_to_none=True)
    ir_drop_pred, _ = model(data, output_task="node")
    ir_components = loss_fn.compute_ir_components(ir_drop_pred, targets, data)
    ir_task = loss_fn.lambda_ir * ir_components["l1_ir"] + loss_fn.lambda_kcl * ir_components["l3_kcl"]
    ir_task.backward()
    ir_grads = _collect_current_grads(params)
    ir_task_log = ir_task.detach()
    components_log = _detach_components(ir_components)
    del ir_drop_pred, ir_components, ir_task

    _restore_rng_state(cpu_state, cuda_state, data.x.device)
    optimizer.zero_grad(set_to_none=True)
    _, em_stress_pred = model(data, output_task="edge")
    em_components = loss_fn.compute_em_components(em_stress_pred, targets, data)
    em_task = loss_fn.lambda_em * em_components["l2_em"] + loss_fn.lambda_pde * em_components["l4_pde"]
    em_task.backward()
    em_grads = _collect_current_grads(params)
    em_task_log = em_task.detach()
    components_log.update(_detach_components(em_components))
    total_log = ir_task_log + em_task_log
    dot = _grad_dot(ir_grads, em_grads, total_log.device)
    del em_stress_pred, em_components, em_task

    optimizer.zero_grad(set_to_none=True)
    conflict = dot.item() < 0.0
    _assign_conflict_gated_grads(model, named_params, ir_grads, em_grads, conflict)

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), grad_clip if grad_clip and grad_clip > 0 else float("inf"),
        error_if_nonfinite=True,
    )
    optimizer.step()
    loss_dict = _make_conflict_loss_dict(total_log, ir_task_log, em_task_log, components_log, loss_fn, dot, conflict, grad_norm)
    return total_log.detach(), loss_dict


def standard_step(model, optimizer, loss_fn, predictions, targets, data, grad_clip=0.0, loss_multiplier=1.0):
    if isinstance(loss_fn, losses.GEMIRLoss):
        loss, loss_dict = loss_fn(predictions, targets, data, model)
    else:
        loss = loss_fn(predictions, targets)
        loss_dict = {"total": loss.item(), "l1_ir": float("nan"), "l2_em": float("nan")}
    optimizer.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    (loss * float(loss_multiplier)).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), grad_clip if grad_clip and grad_clip > 0 else float("inf"),
        error_if_nonfinite=True,
    )
    optimizer.step()
    loss_dict["grad_norm"] = float(grad_norm.item()) if grad_norm is not None else 0.0
    loss_dict["loss_multiplier"] = float(loss_multiplier)
    return loss.detach(), loss_dict


def standard_accumulation_backward(loss_fn, predictions, targets, data, accumulation_steps):
    """Backpropagate one graph while averaging gradients across several designs."""
    if isinstance(loss_fn, losses.GEMIRLoss):
        loss, loss_dict = loss_fn(predictions, targets, data, None)
    else:
        loss = loss_fn(predictions, targets)
        loss_dict = {"total": loss.item(), "l1_ir": float("nan"), "l2_em": float("nan")}
    (loss / float(accumulation_steps)).backward()
    loss_dict["grad_norm"] = 0.0
    return loss.detach(), loss_dict


def design_loss_multiplier(data, configured_weights, weight_by_physical_edges=False, edge_reference=1.0):
    name = getattr(data, "design_name", "")
    if isinstance(name, (list, tuple)):
        name = name[0] if name else ""
    multiplier = float(configured_weights.get(str(name), 1.0)) if configured_weights else 1.0
    if weight_by_physical_edges:
        if hasattr(data, "kcl_edge_mask"):
            edge_count = int(data.kcl_edge_mask.bool().sum().item())
        else:
            edge_count = int(data.edge_index.size(1))
        multiplier *= edge_count / float(edge_reference)
    return multiplier


def apply_physics_loss_schedule(loss_fn, iteration, target_kcl, target_pde, warmup_iters=0, ramp_iters=0):
    """Warm up supervised losses, then linearly introduce physics losses."""
    if not isinstance(loss_fn, losses.GEMIRLoss):
        return 1.0
    if iteration < warmup_iters:
        factor = 0.0
    elif ramp_iters > 0:
        factor = min(1.0, float(iteration - warmup_iters + 1) / float(ramp_iters))
    else:
        factor = 1.0
    loss_fn.lambda_kcl = float(target_kcl) * factor
    loss_fn.lambda_pde = float(target_pde) * factor
    return factor


def validate(model, val_loader, loss_fn, device, logger):
    model.eval()
    totals = {
        "total": 0.0,
        "l1_ir": 0.0,
        "l2_em": 0.0,
        "l3_kcl": 0.0,
        "l4_pde": 0.0,
        "w_l1_ir": 0.0,
        "w_l2_em": 0.0,
        "w_l3_kcl": 0.0,
        "w_l4_pde": 0.0,
        "l1_ir_raw": 0.0,
        "l2_em_raw": 0.0,
    }
    count = 0
    with torch.no_grad():
        for graph_data, targets, _ in tqdm(val_loader, desc="Validating", leave=False):
            graph_data = graph_data.to(device)
            targets = (targets[0].to(device), targets[1].to(device))
            predictions = model(graph_data)
            if isinstance(loss_fn, losses.GEMIRLoss):
                loss, loss_dict = loss_fn(predictions, targets, graph_data, model)
            else:
                loss = loss_fn(predictions, targets)
                loss_dict = {"total": loss.item(), "l1_ir": 0.0, "l2_em": 0.0, "l3_kcl": 0.0, "l4_pde": 0.0}
            for key in totals:
                totals[key] += float(loss_dict.get(key, 0.0))
            count += 1
            del graph_data, targets, predictions, loss, loss_dict
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if count == 0:
        return {"total": float("inf"), "l1_ir": 0.0, "l2_em": 0.0, "l3_kcl": 0.0, "l4_pde": 0.0}
    averages = {key: value / count for key, value in totals.items()}
    logger.info(
        "Validation Loss: %.6f, IR: %.6f, EM: %.6f, KCL: %.6f, PDE: %.6f, "
        "raw=(IR %.6f, EM %.6f), "
        "weighted=(IR %.6f, EM %.6f, KCL %.6f, PDE %.6f)",
        averages["total"],
        averages["l1_ir"],
        averages["l2_em"],
        averages["l3_kcl"],
        averages["l4_pde"],
        averages["l1_ir_raw"],
        averages["l2_em_raw"],
        averages["w_l1_ir"],
        averages["w_l2_em"],
        averages["w_l3_kcl"],
        averages["w_l4_pde"],
    )
    return averages


def _reset_ir_decoder(model):
    for module in model.ir_drop_decoder.modules():
        if module is model.ir_drop_decoder:
            continue
        reset = getattr(module, "reset_parameters", None)
        if callable(reset):
            reset()
    first_linear = next(
        module for module in model.ir_drop_decoder.modules() if isinstance(module, torch.nn.Linear)
    )
    with torch.no_grad():
        if model.ir_decoder_centrality_feature:
            first_linear.weight[:, :-1].zero_()


def _configure_stage(model, stage_mode, reset_ir_decoder=False, freeze_backbone=False, parameter_family=None):
    stage_mode = str(stage_mode or "joint").lower()
    if stage_mode not in {"joint", "ir", "em"}:
        raise ValueError(f"Unsupported stage_mode={stage_mode!r}")
    if parameter_family not in (None, 'node', 'edge'):
        raise ValueError('train_parameter_family must be node or edge')
    if parameter_family is not None and stage_mode != 'joint':
        raise ValueError('Parameter-family training uses stage_mode=joint with explicit task loss weights')
    if stage_mode == "ir" and reset_ir_decoder:
        _reset_ir_decoder(model)
    for name, parameter in model.named_parameters():
        if stage_mode == "joint":
            trainable = True
        elif stage_mode == "ir":
            trainable = name.startswith("ir_drop_decoder.")
        else:
            trainable = not name.startswith("ir_drop_decoder.")
            if freeze_backbone:
                trainable = name.startswith(("em_stress_decoder.", "pinn."))
        if parameter_family is not None:
            trainable = trainable and model.parameter_task(name) == parameter_family
        parameter.requires_grad_(trainable)


def calibrate_edge_voltage_weight(model, loss_fn, dataset, args, device, logger):
    """Set one fixed edge-voltage weight using training-only gradient norms."""
    if (float(args.get("ir_edge_voltage_gradient_ratio", 0.0) or 0.0) <= 0
            or loss_fn.ir_edge_voltage_weight <= 0):
        return
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    # Calibration must not alter the subsequent dropout or tile sampling
    # sequence when the auxiliary constraint is disabled.
    with torch.random.fork_rng(devices=devices):
        return _calibrate_edge_voltage_weight(model, loss_fn, dataset, args, device, logger)


def _calibrate_edge_voltage_weight(model, loss_fn, dataset, args, device, logger):
    ratio = float(args.get("ir_edge_voltage_gradient_ratio", 0.0) or 0.0)
    if ratio <= 0 or loss_fn.ir_edge_voltage_weight <= 0:
        return
    parameters = [p for p in model.parameters() if p.requires_grad]
    count = min(int(args.get("physics_calibration_designs", 3)), len(dataset))
    ordered = sorted(range(len(dataset)), key=lambda i: os.path.getsize(dataset.files[i]))
    indices = [ordered[p] for p in np.linspace(0, len(ordered) - 1, count).round().astype(int)]
    measurements = []
    initial_weight = loss_fn.ir_edge_voltage_weight
    model.train()
    for index in indices:
        graph = dataset.get_full_graph(index).clone().to(device)
        prediction, _ = model(graph, output_task="node")
        components = loss_fn.compute_ir_components(prediction, (graph.y, graph.edge_y), graph)
        edge_loss = components["l_ir_edge_voltage"]
        supervision = components["l1_ir"] - initial_weight * edge_loss
        norms = []
        for value in (supervision, edge_loss):
            grads = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
            squared = sum(g.detach().square().sum() for g in grads if g is not None)
            norms.append(float(squared.sqrt()) if torch.is_tensor(squared) else 0.0)
            del grads
        if np.isfinite(norms).all() and norms[1] > 1e-20:
            measurements.append({"design": Path(dataset.files[index]).stem,
                                 "supervision_gradient_norm": norms[0],
                                 "edge_voltage_gradient_norm": norms[1],
                                 "weight": ratio * norms[0] / norms[1]})
        del graph, prediction, components, edge_loss, supervision, value
    if not measurements:
        raise ValueError("Could not calibrate edge voltage loss on the training graphs")
    weight = float(np.clip(np.median([m["weight"] for m in measurements]), 1e-10, 1e8))
    loss_fn.ir_edge_voltage_weight = weight
    args["ir_edge_voltage_weight"] = weight
    args["calibrated_edge_voltage_weight"] = {
        "gradient_ratio": ratio, "weight": weight, "measurements": measurements,
        "scope": "training designs only; fixed for this stage",
    }
    logger.info("Edge voltage gradient calibration: weight=%.9g ratio=%.4g measurements=%s",
                weight, ratio, measurements)


def calibrate_physics_weights(model, loss_fn, dataset, args, device, logger):
    """Calibrate on training graphs once, then keep stage weights fixed."""
    ratio = float(args.get("physics_gradient_ratio", 0.0) or 0.0)
    if ratio <= 0 or not (loss_fn.lambda_kcl or loss_fn.lambda_pde):
        return
    parameters = [p for p in model.parameters() if p.requires_grad]
    measurements = {"kcl": [], "pde": []}
    model.train()
    count = min(int(args.get("physics_calibration_designs", 3)), len(dataset))
    ordered = sorted(range(len(dataset)), key=lambda i: os.path.getsize(dataset.files[i]))
    positions = np.linspace(0, len(ordered) - 1, count).round().astype(int)
    indices = [ordered[position] for position in positions]
    for index in indices:
        graph = dataset.get_full_graph(index).clone().to(device)
        for task, supervised, physical, active in (
            ("kcl", "l1_ir", "l3_kcl", loss_fn.lambda_kcl),
            ("pde", "l2_em", "l4_pde", loss_fn.lambda_pde),
        ):
            if not active:
                continue
            if task == "kcl":
                prediction, _ = model(graph, output_task="node")
                components = loss_fn.compute_ir_components(prediction, (graph.y, graph.edge_y), graph)
            else:
                _, prediction = model(graph, output_task="edge")
                components = loss_fn.compute_em_components(prediction, (graph.y, graph.edge_y), graph)
            norms = []
            for name in (supervised, physical):
                value = components[name]
                if not value.requires_grad:
                    norms.append(0.0)
                    continue
                gradients = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
                squared = sum(g.detach().square().sum() for g in gradients if g is not None)
                norms.append(float(squared.sqrt()) if torch.is_tensor(squared) else 0.0)
                del gradients
            if np.isfinite(norms).all() and norms[1] > 1e-20:
                supervised_weight = loss_fn.lambda_ir if task == "kcl" else loss_fn.lambda_em
                measurements[task].append(ratio * supervised_weight * norms[0] / norms[1])
            del prediction, components, value
        del graph
    for task in ("kcl", "pde"):
        values = measurements[task]
        if values:
            weight = float(np.clip(np.median(values), 1e-14, 1e12))
            setattr(loss_fn, "lambda_" + task, weight)
            logger.info("Physics calibration %s: fixed weight=%.9g, target gradient ratio=%.4g, designs=%d",
                        task, weight, ratio, len(values))
    args["calibrated_physics_weights"] = {
        "lambda_kcl": loss_fn.lambda_kcl, "lambda_pde": loss_fn.lambda_pde,
        "gradient_ratio": ratio, "training_design_count": count,
        "training_designs": [os.path.basename(dataset.files[i]) for i in indices],
    }


def extend_feature_state(state, model, config):
    return state



def calibrate_supervision_weights(model, loss_fn, dataset, args, device, logger):
    ratio = float(args.get("supervision_gradient_ratio", 0.0))
    if ratio <= 0 or not (loss_fn.lambda_ir and loss_fn.lambda_em):
        return
    parameters = [p for name, p in model.named_parameters() if p.requires_grad
                  and not name.startswith(("ir_drop_decoder.", "em_stress_decoder.", "pinn."))]
    if not parameters:
        return
    measurements = []
    count = min(int(args.get("supervision_calibration_designs", 3)), len(dataset))
    for index in np.linspace(0, len(dataset) - 1, count).round().astype(int):
        graph = dataset[int(index)].clone().to(device)
        prediction = model(graph)
        ir = loss_fn.compute_ir_components(prediction[0], (graph.y, graph.edge_y), graph)["l1_ir"]
        em = loss_fn.compute_em_components(prediction[1], (graph.y, graph.edge_y), graph)["l2_em"]
        norms = []
        for loss in (ir, em):
            gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
            norm = sum(g.detach().square().sum() for g in gradients if g is not None).sqrt()
            norms.append(float(norm))
        if norms[0] > 1e-12 and np.isfinite(norms).all():
            measurements.append({"design": Path(dataset.files[int(index)]).stem,
                                 "ir_gradient_norm": norms[0], "em_gradient_norm": norms[1]})
        del graph, prediction, ir, em, gradients
    if measurements:
        weight = float(np.clip(np.median([ratio * loss_fn.lambda_em * r["em_gradient_norm"] /
                                         r["ir_gradient_norm"] for r in measurements]), .1, 100.))
        loss_fn.lambda_ir = weight
        args["calibrated_supervision"] = {"lambda_ir": weight, "target_ratio": ratio,
                                          "training_measurements": measurements}
        logger.info("Supervision gradient calibration: lambda_ir=%.8g, measurements=%s", weight, measurements)


def train_stage(stage_config, gpu="0", cpu=False):
    arg_dict = dict(stage_config)
    arg_dict["gpu"] = gpu
    arg_dict["cpu"] = bool(cpu)
    torch.set_float32_matmul_precision(arg_dict.get("matmul_precision", "highest"))

    if arg_dict.get("data_dir") is None:
        arg_dict["data_dir"] = "data/raw"
    if arg_dict.get("processed_dir") is None:
        arg_dict["processed_dir"] = "./data/processed"
    if arg_dict.get("metal_layers") is None:
        arg_dict["metal_layers"] = "all"
    arg_dict.setdefault("batch_size", 1)
    arg_dict.setdefault("max_iters", 1000)
    arg_dict.setdefault("lr", 1e-3)
    arg_dict.setdefault("weight_decay", 1e-4)

    set_global_seed(arg_dict.get("seed", 42))

    logger, log_dir = build_logger(arg_dict)
    logger.info(arg_dict)
    device = parse_device(arg_dict)
    logger.info("using device %s for training", device)

    with open(os.path.join(log_dir, "train.json"), "wt") as handle:
        json.dump(arg_dict, handle, indent=4)

    writer = SummaryWriter(log_dir) if SummaryWriter is not None else None

    logger.info("===> Loading datasets")
    train_args = arg_dict.copy()
    train_args["mode"] = "train"
    train_dataset = build_dataset(train_args)
    skip_validation = bool(arg_dict.get("skip_validation", False))
    val_dataset = None
    if not skip_validation:
        val_args = arg_dict.copy()
        val_args["mode"] = "val"
        val_dataset = build_dataset(val_args)
    logger.info(
        "dataset split: train=%d %s",
        len(train_dataset.dataset),
        [os.path.basename(path) for path in train_dataset.dataset.files],
    )
    if val_dataset is not None:
        logger.info(
            "dataset split: val=%d %s",
            len(val_dataset.dataset),
            [os.path.basename(path) for path in val_dataset.dataset.files],
        )
    else:
        logger.info("validation disabled; use final_model.pth after fixed-iteration training")

    monitor_dataset = None
    monitor_mode = arg_dict.get("monitor_metrics_mode")
    if monitor_mode:
        monitor_args = arg_dict.copy()
        monitor_args["mode"] = str(monitor_mode)
        monitor_dataset = build_dataset(monitor_args)
        logger.info(
            "metric monitor: mode=%s designs=%d %s",
            monitor_mode,
            len(monitor_dataset.dataset),
            [os.path.basename(path) for path in monitor_dataset.dataset.files],
        )

    logger.info("===> Building model")
    model = build_model(arg_dict).to(device)
    resume_checkpoint = arg_dict.get("resume_checkpoint")
    checkpoint_data = None
    continue_training = bool(arg_dict.get("continue_training", False))
    if resume_checkpoint:
        checkpoint_data = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        state_dict = checkpoint_data["state_dict"] if isinstance(checkpoint_data, dict) and "state_dict" in checkpoint_data else checkpoint_data
        state_dict = extend_feature_state(state_dict, model, arg_dict)
        model.load_state_dict(state_dict)
        logger.info("Loaded model weights from %s", resume_checkpoint)
    _configure_stage(
        model,
        arg_dict.get("stage_mode", "joint"),
        reset_ir_decoder=bool(arg_dict.get("reset_ir_decoder", False)),
        freeze_backbone=bool(arg_dict.get("freeze_backbone", False)),
        parameter_family=arg_dict.get("train_parameter_family"),
    )
    if arg_dict.get("train_parameter_family"):
        logger.info("Train only the %s parameter family; the opposite family's outputs can still depend on cross-layer inputs",
                    arg_dict["train_parameter_family"])
    logger.info("trainable parameters: %d", sum(p.numel() for p in model.parameters() if p.requires_grad))
    loss_fn = build_loss(arg_dict).to(device)
    recalibrate = bool(arg_dict.get("recalibrate_physics_on_resume", False))
    if not continue_training or recalibrate:
        calibrate_supervision_weights(model, loss_fn, train_dataset.dataset, arg_dict, device, logger)
        calibrate_edge_voltage_weight(model, loss_fn, train_dataset.dataset, arg_dict, device, logger)
        calibrate_physics_weights(model, loss_fn, train_dataset.dataset, arg_dict, device, logger)
        with open(os.path.join(log_dir, "train.json"), "wt") as handle:
            json.dump(arg_dict, handle, indent=4)
    saved_loss_weights = checkpoint_data.get("loss_weights") if continue_training and not recalibrate and isinstance(checkpoint_data, dict) else None
    if saved_loss_weights:
        loss_fn.lambda_ir = float(saved_loss_weights["lambda_ir"])
        loss_fn.lambda_em = float(saved_loss_weights["lambda_em"])
        loss_fn.ir_edge_voltage_weight = float(saved_loss_weights.get(
            "ir_edge_voltage_weight", loss_fn.ir_edge_voltage_weight))
        target_lambda_kcl = float(saved_loss_weights["target_lambda_kcl"])
        target_lambda_pde = float(saved_loss_weights["target_lambda_pde"])
        logger.info("Restored loss weights from checkpoint")
    else:
        target_lambda_kcl = float(getattr(loss_fn, "lambda_kcl", 0.0))
        target_lambda_pde = float(getattr(loss_fn, "lambda_pde", 0.0))
    physics_warmup_iters = max(0, int(arg_dict.get("physics_warmup_iters", 0) or 0))
    physics_ramp_iters = max(0, int(arg_dict.get("physics_ramp_iters", 0) or 0))
    if physics_warmup_iters or physics_ramp_iters:
        logger.info(
            "physics loss schedule: supervised warmup=%d linear ramp=%d target=(KCL %.6g, PDE %.6g)",
            physics_warmup_iters,
            physics_ramp_iters,
            target_lambda_kcl,
            target_lambda_pde,
        )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("The training stage has no trainable parameters")
    multiplier = float(arg_dict.get("backbone_lr_multiplier", 1.0))
    if multiplier <= 0:
        raise ValueError("backbone_lr_multiplier must be positive")
    parameter_groups = trainable_parameters
    if multiplier != 1.0:
        decoder = [p for name, p in model.named_parameters()
                   if p.requires_grad and name.startswith(("ir_drop_decoder.", "em_stress_decoder.", "pinn."))]
        backbone = [p for name, p in model.named_parameters()
                    if p.requires_grad and not name.startswith(("ir_drop_decoder.", "em_stress_decoder.", "pinn."))]
        parameter_groups = []
        if decoder:
            parameter_groups.append({"params": decoder, "lr": arg_dict["lr"]})
        if backbone:
            parameter_groups.append({"params": backbone, "lr": arg_dict["lr"] * multiplier})
        logger.info("Backbone learning-rate multiplier: %.6g", multiplier)
    optimizer = optim.AdamW(parameter_groups, lr=arg_dict["lr"], betas=(0.9, 0.999), weight_decay=arg_dict["weight_decay"])
    scheduler = CosineRestartLr(arg_dict["lr"], [arg_dict["max_iters"]], [1], min_lr=arg_dict.get("min_lr", 1e-7))
    scheduler.set_init_lr(optimizer)
    if continue_training:
        if not isinstance(checkpoint_data, dict) or "optimizer" not in checkpoint_data or "scheduler" not in checkpoint_data:
            raise ValueError("continue_training requires a full checkpoint with optimizer and scheduler state")
        saved_periods = list(checkpoint_data["scheduler"].get("periods", []))
        if sum(saved_periods) != int(arg_dict["max_iters"]) and not arg_dict.get("allow_schedule_extension", False):
            raise ValueError(
                "max_iters differs from the saved LR schedule; use the original total for an exact resume, "
                "or explicitly set allow_schedule_extension=true"
            )
        optimizer.load_state_dict(checkpoint_data["optimizer"])
        if sum(saved_periods) == int(arg_dict["max_iters"]):
            scheduler.load_state_dict(checkpoint_data["scheduler"])
        logger.info("Restored AdamW and LR scheduler state from iteration %d", int(checkpoint_data.get("iter", 0)))
    grad_clip = float(arg_dict.get("grad_clip", 0.0) or 0.0)
    gradient_accumulation_steps = max(1, int(arg_dict.get("gradient_accumulation_steps", 1) or 1))
    design_loss_weights = dict(arg_dict.get("design_loss_weights") or {})
    weight_loss_by_physical_edges = bool(arg_dict.get("weight_loss_by_physical_edges", False))
    edge_count_reference = float(arg_dict.get("edge_count_reference", 100000.0) or 100000.0)
    if design_loss_weights:
        logger.info("Using per-design loss multipliers: %s", design_loss_weights)
    if weight_loss_by_physical_edges:
        logger.info("Weighting graph loss by physical edge count / %.1f", edge_count_reference)

    use_cg_flag = arg_dict.get("use_conflict_gated")
    if use_cg_flag is None:
        use_cg_flag = True
    use_conflict_gated = use_cg_flag and isinstance(loss_fn, losses.GEMIRLoss)
    conflict_gated_start_iter = max(0, int(arg_dict.get("conflict_gated_start_iter", 0) or 0))
    if use_conflict_gated and conflict_gated_start_iter:
        logger.info("Joint gradient warmup for %d updates, then Conflict-Gated updates",
                    conflict_gated_start_iter)
    if gradient_accumulation_steps > 1 and use_conflict_gated:
        raise ValueError("gradient_accumulation_steps > 1 currently requires use_conflict_gated=false")
    if gradient_accumulation_steps > 1:
        logger.info("Averaging gradients across %d consecutive designs per optimizer update", gradient_accumulation_steps)
    recompute_conflict_gated = bool(arg_dict.get("recompute_conflict_gated") or False)
    print_freq = max(1, min(100, arg_dict["max_iters"] // 10 if arg_dict["max_iters"] >= 10 else 1))
    save_freq = max(1, arg_dict.get("save_freq", arg_dict["max_iters"] // 10 if arg_dict["max_iters"] >= 10 else 1))
    val_freq = max(1, arg_dict.get("val_freq", print_freq))
    monitor_freq = max(1, int(arg_dict.get("monitor_metrics_freq", val_freq) or val_freq))
    best_val_loss = float(checkpoint_data.get("best_val_loss", float("inf"))) if continue_training else float("inf")

    iter_num = int(checkpoint_data.get("iter", 0)) if continue_training else 0
    if continue_training:
        _restore_full_rng_state(checkpoint_data.get("rng_state"))
    sampling_start = int(arg_dict.get("spatial_sampling_start_iter", 0))
    train_dataset.dataset.sampling_enabled = iter_num >= sampling_start
    running = {}
    accumulation_count = 0
    if gradient_accumulation_steps > 1:
        optimizer.zero_grad(set_to_none=True)

    while iter_num < arg_dict["max_iters"]:
        model.train()
        for graph_data, targets, _ in tqdm(train_dataset, desc=f"Iter {iter_num}/{arg_dict['max_iters']}", leave=False):
            physics_factor = apply_physics_loss_schedule(
                loss_fn,
                iter_num,
                target_lambda_kcl,
                target_lambda_pde,
                warmup_iters=physics_warmup_iters,
                ramp_iters=physics_ramp_iters,
            )
            graph_data = graph_data.to(device)
            targets = (targets[0].to(device), targets[1].to(device))
            scheduler.set_lr(optimizer, scheduler.get_regular_lr(iter_num))

            conflict_gated_active = use_conflict_gated and iter_num >= conflict_gated_start_iter
            if conflict_gated_active and recompute_conflict_gated:
                _, loss_dict = conflict_gated_step(
                    model,
                    optimizer,
                    loss_fn,
                    None,
                    targets,
                    graph_data,
                    grad_clip=grad_clip,
                    recompute=True,
                )
            else:
                predictions = model(graph_data)
                if conflict_gated_active:
                    _, loss_dict = conflict_gated_step(model, optimizer, loss_fn, predictions, targets, graph_data, grad_clip=grad_clip)
                elif gradient_accumulation_steps > 1:
                    _, loss_dict = standard_accumulation_backward(
                        loss_fn, predictions, targets, graph_data, gradient_accumulation_steps
                    )
                    accumulation_count += 1
                    if accumulation_count == gradient_accumulation_steps:
                        grad_norm = None
                        if grad_clip and grad_clip > 0:
                            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        accumulation_count = 0
                        loss_dict["grad_norm"] = float(grad_norm.item()) if grad_norm is not None else 0.0
                else:
                    _, loss_dict = standard_step(
                        model,
                        optimizer,
                        loss_fn,
                        predictions,
                        targets,
                        graph_data,
                        grad_clip=grad_clip,
                        loss_multiplier=design_loss_multiplier(
                            graph_data,
                            design_loss_weights,
                            weight_by_physical_edges=weight_loss_by_physical_edges,
                            edge_reference=edge_count_reference,
                        ),
                    )

            loss_dict["physics_factor"] = physics_factor

            for key, value in loss_dict.items():
                running[key] = running.get(key, 0.0) + float(value)
            iter_num += 1
            train_dataset.dataset.sampling_enabled = iter_num >= sampling_start

            optimizer_updated = gradient_accumulation_steps == 1 or accumulation_count == 0

            if iter_num % save_freq == 0 and optimizer_updated:
                checkpoint(
                    logger, model, optimizer, scheduler, loss_fn, iter_num, log_dir, arg_dict,
                    best_val_loss, target_lambda_kcl, target_lambda_pde,
                )

            if val_dataset is not None and iter_num % val_freq == 0 and optimizer_updated:
                val_metrics = validate(model, val_dataset, loss_fn, device, logger)
                val_loss = val_metrics["total"]
                if writer is not None:
                    writer.add_scalar("Loss/val_total", val_loss, iter_num)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = _training_state(
                        model, optimizer, scheduler, loss_fn, iter_num, arg_dict,
                        best_val_loss, target_lambda_kcl, target_lambda_pde,
                    )
                    best_state["val_metrics"] = val_metrics
                    torch.save(best_state, os.path.join(log_dir, "best_model.pth"))
                    logger.info("New best model saved at iteration %d", iter_num)

            if monitor_dataset is not None and iter_num % monitor_freq == 0 and optimizer_updated:
                from test import evaluate_model

                monitor_metrics = evaluate_model(
                    model,
                    monitor_dataset,
                    device,
                    use_physical_edge_labels=bool(arg_dict.get("use_physical_edge_labels", False)),
                    config=arg_dict,
                )
                monitor_path = os.path.join(log_dir, f"{monitor_mode}_metrics_iter{iter_num}.json")
                with open(monitor_path, "wt") as handle:
                    json.dump(monitor_metrics, handle, indent=4)
                ir_metrics = monitor_metrics["ir_grid_metrics"]
                em_metrics = monitor_metrics["em_edge_metrics"]
                logger.info(
                    "Monitor %s@%d: IR MAE=%.6f F1=%.6f CC=%.6f MIRDE=%.6f; "
                    "EM RMSE=%.6f MER=%.6f%% R2=%.6f",
                    monitor_mode,
                    iter_num,
                    ir_metrics["ir_mae_x1e4V"],
                    ir_metrics["ir_f1"],
                    ir_metrics["ir_cc"],
                    ir_metrics["ir_mirde_x1e4V"],
                    em_metrics["em_rmse_x1e6Pa"],
                    em_metrics["em_mer_pct"],
                    em_metrics["em_r2"],
                )
                model.train()

            if iter_num % print_freq == 0 or iter_num >= arg_dict["max_iters"]:
                denom = print_freq if iter_num % print_freq == 0 else max(1, iter_num % print_freq)
                avg = {key: value / denom for key, value in running.items()}
                logger.info(
                    "===> Iters[%d/%d]: total=%.6f IR=%.6f EM=%.6f KCL=%.6f PDE=%.6f "
                    "raw=(IR %.6f, EM %.6f) weighted=(IR %.6f, EM %.6f, KCL %.6f, PDE %.6f) "
                    "conflict=%.3f grad_norm=%.3f",
                    iter_num,
                    arg_dict["max_iters"],
                    avg.get("total", 0.0),
                    avg.get("l1_ir", 0.0),
                    avg.get("l2_em", 0.0),
                    avg.get("l3_kcl", 0.0),
                    avg.get("l4_pde", 0.0),
                    avg.get("l1_ir_raw", avg.get("l1_ir", 0.0)),
                    avg.get("l2_em_raw", avg.get("l2_em", 0.0)),
                    avg.get("w_l1_ir", 0.0),
                    avg.get("w_l2_em", 0.0),
                    avg.get("w_l3_kcl", 0.0),
                    avg.get("w_l4_pde", 0.0),
                    avg.get("conflict", 0.0),
                    avg.get("grad_norm", 0.0),
                )
                if writer is not None:
                    for key, value in avg.items():
                        writer.add_scalar(f"Loss/{key}", value, iter_num)
                running = {}

            if iter_num >= arg_dict["max_iters"]:
                break

    final_model_path = os.path.join(log_dir, "final_model.pth")
    torch.save(
        _training_state(
            model, optimizer, scheduler, loss_fn, iter_num, arg_dict,
            best_val_loss, target_lambda_kcl, target_lambda_pde,
        ),
        final_model_path,
    )
    logger.info("Final model saved at iteration %d", iter_num)
    if writer is not None:
        writer.close()
    return final_model_path

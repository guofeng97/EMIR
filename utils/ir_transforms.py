import math

import torch


LOG_IR_MODES = {"log", "ln", "natural_log"}


def is_log_ir_mode(mode) -> bool:
    return str(mode or "").lower() in LOG_IR_MODES


def ir_log_eps(config_or_value=None) -> float:
    if isinstance(config_or_value, dict):
        value = config_or_value.get("ir_log_eps", None)
    else:
        value = config_or_value
    if value is None:
        value = 1.0e-12
    return float(value)


def encode_ir_target(ir_drop_target: torch.Tensor, mode: str, *, log_eps=1.0e-12, log_scale=1.0e4) -> torch.Tensor:
    mode = str(mode or "mse").lower()
    if mode == "mse":
        return ir_drop_target
    if mode == "log1p":
        scale = ir_drop_target.new_tensor(float(log_scale))
        return torch.log1p(ir_drop_target.clamp_min(0.0) * scale)
    if is_log_ir_mode(mode):
        eps = ir_drop_target.new_tensor(float(log_eps))
        return torch.log(ir_drop_target.clamp_min(eps))
    raise ValueError(f"Unsupported ir_loss_mode: {mode}")


def decode_ir_prediction(ir_drop_pred: torch.Tensor, mode: str, *, log_eps=1.0e-12, max_value=1.0) -> torch.Tensor:
    mode = str(mode or "mse").lower()
    if is_log_ir_mode(mode):
        min_log = math.log(float(log_eps))
        max_log = math.log(float(max_value))
        return ir_drop_pred.clamp(min=min_log, max=max_log).exp()
    return ir_drop_pred


def decode_ir_prediction_from_config(ir_drop_pred: torch.Tensor, config: dict) -> torch.Tensor:
    decoded = decode_ir_prediction(
        ir_drop_pred,
        config.get("ir_loss_mode", "mse"),
        log_eps=ir_log_eps(config),
        max_value=float(config.get("ir_decode_max_value", 1.0)),
    )
    if str(config.get("ir_loss_mode", "mse")).lower() == "mse":
        decoded = decoded / float(config.get("ir_target_scale", 1.0))
    return decoded

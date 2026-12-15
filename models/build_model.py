"""Construct the graph model from configuration values."""
import inspect
import torch
from models.GEMIR import GEMIR


def build_model(config):
    arguments = inspect.signature(GEMIR).parameters
    model = GEMIR(**{key: config[key] for key in arguments if key in config})
    scale = float(config.get('initial_head_weight_scale', .01))
    with torch.no_grad():
        model.ir_drop_decoder.net[-1].weight.mul_(scale)
        model.em_stress_decoder.net[-1].weight.mul_(scale)
    return model

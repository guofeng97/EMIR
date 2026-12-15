import torch


def encode_em_target(target: torch.Tensor, *, standardize=False, mean=0.0, std=1.0):
    if not standardize:
        return target
    return (target - target.new_tensor(float(mean))) / target.new_tensor(max(float(std), 1.0e-12))


def decode_em_prediction(prediction: torch.Tensor, *, standardize=False, mean=0.0, std=1.0):
    if not standardize:
        return prediction
    return prediction * prediction.new_tensor(max(float(std), 1.0e-12)) + prediction.new_tensor(float(mean))


def decode_em_prediction_from_config(prediction: torch.Tensor, config: dict):
    if bool(config.get("em_standardize", False)):
        return decode_em_prediction(
            prediction,
            standardize=True,
            mean=float(config.get("em_mean", 0.0) or 0.0),
            std=float(config.get("em_std", 1.0) or 1.0),
        )
    return prediction / float(config.get("em_target_scale", 1.0))

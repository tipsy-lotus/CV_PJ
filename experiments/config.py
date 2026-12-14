import math
from models import validate_model_config

def validate_config(config):
    modules = config["modules"]
    known = {"color_jitter", "mixstyle", "boundary_head", "weighted_ce", "class_aware_sampling",
             "fourier_style_mix", "adaptive_style", "boundary_guided_skip", "scale_aware_sampling", "csas"}
    if set(modules) != known or any(type(v) is not bool for v in modules.values()):
        raise ValueError("Unknown/missing module flags or non-boolean switch")
    for name in ("fourier_style_mix", "adaptive_style", "boundary_guided_skip", "scale_aware_sampling", "csas"):
        if modules[name]:
            raise NotImplementedError(f"TODO: {name}; see docs/modules.md")
    weights = config["loss"].get("class_weights")
    if modules["weighted_ce"]:
        if not weights or len(weights)!=4 or any(not math.isfinite(v) or v<=0 for v in weights):
            raise ValueError("weighted_ce requires four positive finite training-derived class_weights")
    elif weights is not None:
        raise ValueError("class_weights supplied but weighted_ce disabled")
    validate_model_config(config)

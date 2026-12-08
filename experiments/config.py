import math

def validate_config(config):
    modules = config["modules"]
    known = {"color_jitter", "mixstyle", "boundary_head", "weighted_ce", "class_aware_sampling",
             "fourier_style_mix", "adaptive_style", "boundary_guided_skip", "scale_aware_sampling", "csas"}
    if set(modules) != known or any(type(v) is not bool for v in modules.values()):
        raise ValueError("Unknown/missing module flags or non-boolean switch")
    for name in ("fourier_style_mix", "adaptive_style", "boundary_guided_skip"):
        if modules[name]:
            raise NotImplementedError(f"TODO: {name}; see docs/modules.md")
    options = config.get("class_scale", {})
    if sum(modules[k] for k in ("class_aware_sampling", "scale_aware_sampling", "csas")) > 1:
        raise ValueError("Use exactly one sampling mode; csas is the joint mode")
    if (modules["scale_aware_sampling"] or modules["csas"]) and not options.get("enabled"):
        raise ValueError("Scale sampling requires class_scale.enabled")
    if options.get("enabled"):
        if not 0 <= options.get("uniform_mix", .5) <= 1 or options.get("cap", 3) < 1:
            raise ValueError("Invalid class_scale settings")
    weights = config["loss"].get("class_weights")
    if modules["weighted_ce"]:
        if not (weights is None and options.get("enabled") and options.get("auto_weights")) and (not weights or len(weights)!=4 or any(not math.isfinite(v) or v<=0 for v in weights)):
            raise ValueError("weighted_ce requires four positive finite training-derived class_weights")
    elif weights is not None:
        raise ValueError("class_weights supplied but weighted_ce disabled")

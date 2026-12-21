import math
from models import validate_model_config

def validate_config(config):
    modules = config["modules"]
    known = {"color_jitter", "mixstyle", "boundary_head", "weighted_ce", "class_aware_sampling",
             "fourier_style_mix", "adaptive_style", "boundary_guided_skip", "scale_aware_sampling", "csas"}
    # Optional flag keeps previous resolved configs compatible with --resume.
    if set(modules) - {"fosmix"} != known or any(type(v) is not bool for v in modules.values()):
        raise ValueError("Unknown/missing module flags or non-boolean switch")
    if "scale_consistency" in config:
        validate_abc(config)
    if modules.get("fosmix"):
        if any(modules[k] for k in ("fourier_style_mix", "mixstyle", "boundary_head")):
            raise ValueError("Run FOSMix separately from Fourier Mix, MixStyle and boundary_head")
        for key in ("sparsity", "inverse_variance", "consistency"):
            value = config.get("fosmix", {}).get(key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"fosmix.{key} must be finite and nonnegative")
    if modules["fourier_style_mix"]:
        for key in ("probability", "max_weight"):
            value = config.get("fourier", {}).get(key)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"fourier.{key} must be in [0, 1]")
    for name in ("adaptive_style", "scale_aware_sampling", "csas"):
        if modules[name]:
            raise NotImplementedError(f"TODO: {name}; see docs/modules.md")
    weights = config["loss"].get("class_weights")
    if modules["weighted_ce"]:
        if not weights or len(weights)!=4 or any(not math.isfinite(v) or v<=0 for v in weights):
            raise ValueError("weighted_ce requires four positive finite training-derived class_weights")
    elif weights is not None:
        raise ValueError("class_weights supplied but weighted_ce disabled")
    validate_model_config(config)

    if "mixstyle_clustering" in config:
        clustering = config["mixstyle_clustering"]
        if not modules["mixstyle"]:
            raise ValueError("mixstyle_clustering requires modules.mixstyle")
        if clustering.get("pairing") not in ("random", "cross_cluster"):
            raise ValueError("MixStyle cluster pairing must be random or cross_cluster")
        clusters = clustering.get("clusters")
        if (not isinstance(clusters, list) or len(clusters) != 2
                or any(type(value) is not int or value < 1 for value in clusters)
                or clusters[0] == clusters[1]):
            raise ValueError("MixStyle requires two distinct positive cluster IDs")
        if not isinstance(clustering.get("csv"), str) or not clustering["csv"]:
            raise ValueError("mixstyle_clustering.csv must specify the cluster assignment CSV")


def validate_abc(config):
    required = {"fourier_style_mix", "color_jitter", "boundary_head", "boundary_guided_skip"}
    if {key for key, active in config["modules"].items() if active} != required:
        raise ValueError("ABC1 and its AB control require the four AB modules")
    abc2 = config["experiment"]["name"] == "ABC2_AB_C8_EMA_s42"
    if "class_views" in config or ("ema" in config and not abc2):
        raise ValueError("EMA is reserved for ABC2 and extra color views are disabled")
    if abc2 and (config.get("ema") != {"decay": 0.999}
                 or config["scale_consistency"]["enabled"] is not True
                 or config["experiment"]["seed"] != 42):
        raise ValueError("ABC2 requires ABC1 scale consistency, seed 42 and EMA 0.999")
    scale = config["scale_consistency"]
    keys = {"enabled", "probability", "scale", "weight", "warmup_epochs", "ramp_epochs", "boundary_radius"}
    if not isinstance(scale, dict) or set(scale) != keys or type(scale["enabled"]) is not bool:
        raise ValueError("Invalid scale_consistency fields")
    for key in ("probability", "scale", "weight"):
        v = scale[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Invalid scale_consistency.{key}")
    if scale["probability"] > 1 or scale["scale"] >= 1:
        raise ValueError("Use probability <= 1 and scale < 1")
    for key in ("warmup_epochs", "ramp_epochs", "boundary_radius"):
        if type(scale[key]) is not int or scale[key] < (1 if key == "ramp_epochs" else 0):
            raise ValueError(f"Invalid scale_consistency.{key}")

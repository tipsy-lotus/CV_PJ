import math

def validate_config(config):
    modules = config["modules"]
    known = {"color_jitter", "mixstyle", "boundary_head", "weighted_ce", "class_aware_sampling",
             "fourier_style_mix", "adaptive_style", "boundary_guided_skip", "scale_aware_sampling", "csas"}
    # Optional flag keeps previous resolved configs compatible with --resume.
    if set(modules) - {"fosmix"} != known or any(type(v) is not bool for v in modules.values()):
        raise ValueError("Unknown/missing module flags or non-boolean switch")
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
    for name in ("adaptive_style", "boundary_guided_skip", "scale_aware_sampling", "csas"):
        if modules[name]:
            raise NotImplementedError(f"TODO: {name}; see docs/modules.md")
    weights = config["loss"].get("class_weights")
    if modules["weighted_ce"]:
        if not weights or len(weights)!=4 or any(not math.isfinite(v) or v<=0 for v in weights):
            raise ValueError("weighted_ce requires four positive finite training-derived class_weights")
    elif weights is not None:
        raise ValueError("class_weights supplied but weighted_ce disabled")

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

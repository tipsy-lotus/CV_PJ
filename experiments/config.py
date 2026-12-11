import math

def validate_region_options(evaluation):
    thresholds = evaluation.get('region_thresholds')
    minimum = evaluation.get('region_min_area')
    if not isinstance(thresholds, list) or len(thresholds) != 4 or type(minimum) not in (int, float) or not math.isfinite(minimum) or not 0 < minimum < 1:
        raise ValueError('Fixed training-derived region thresholds are required')
    for bounds in thresholds[1:]:
        if bounds is not None and (not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in bounds) or not minimum <= bounds[0] <= bounds[1] <= 1):
            raise ValueError('Invalid target region thresholds')


def validate_target_crop(config):
    crop = config.get('target_crop', {})
    if not isinstance(crop, dict):
        raise ValueError('target_crop must be a configuration mapping')
    if crop:
        if set(crop) != {'enabled', 'cache', 'guided_probability', 'max_attempts'} or type(crop['enabled']) is not bool:
            raise ValueError('Invalid target_crop configuration')
        q, attempts = crop['guided_probability'], crop['max_attempts']
        if type(q) not in (int, float) or not math.isfinite(q) or not 0 <= q <= 1 or type(attempts) is not int or not 1 <= attempts <= 32:
            raise ValueError('Invalid target crop probability or attempt limit')
        if not isinstance(crop['cache'], str) or not crop['cache'].strip():
            raise ValueError('Target crop requires a cache directory')
        if crop['enabled']:
            validate_region_options(config.get('evaluation', {}))

def validate_config(config):
    validate_target_crop(config)
    context = config.get('context_scale', {})
    if not isinstance(context, dict):
        raise ValueError('context_scale must be a mapping')
    if context:
        if set(context) != {'enabled', 'probability', 'min_scale', 'max_scale'} or type(context['enabled']) is not bool:
            raise ValueError('Invalid context_scale configuration')
        if any(type(context[k]) not in (int, float) or not math.isfinite(context[k])
               for k in ('probability', 'min_scale', 'max_scale')):
            raise ValueError('Context scale parameters must be finite numbers')
        if not 0 <= context['probability'] <= 1 or not 0 < context['min_scale'] <= context['max_scale'] <= 1:
            raise ValueError('Invalid context scale probability or interval')
        if context['enabled'] and (config.get('target_crop', {}).get('enabled') or
                                   config.get('class_scale', {}).get('enabled') or
                                   any(config.get('modules', {}).get(key) for key in
                                       ('weighted_ce', 'class_aware_sampling', 'scale_aware_sampling', 'csas'))):
            raise ValueError('Validate context_scale independently of target crop and class_scale first')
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

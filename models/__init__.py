"""Model selection shared by training and checkpoint loading."""

import math

HRNET_VARIANTS = ("standard", "no_exchange", "shallow_ibn", "single_prototype", "multi_prototype")
UNET_VARIANTS = {
    "resnet34": ("ibn", "pyramid", "sobel", "shape"),
    "mscan_t": ("progressive", "progressive_skip4"),
}
ARCHITECTURES = (
    *({"name": "unet", "encoder": encoder, "variant": variant}
      for encoder, variants in UNET_VARIANTS.items() for variant in variants),
    *({"name": "hrnetv2", "encoder": "hrnet_w18", "variant": v} for v in HRNET_VARIANTS),
    {"name": "segnext", "encoder": "mscan_t"},
    {"name": "segformer", "encoder": "mit_b1"},
)


def validate_model_config(config):
    model = config["model"]
    if model.get("variant") == "shape":
        shape = config.get("shape")
        if not isinstance(shape, dict) or set(shape) != {"radius", "weight"}:
            raise ValueError("D11 requires shape.radius and shape.weight")
        if type(shape["radius"]) is not int or shape["radius"] < 1:
            raise ValueError("shape.radius must be a positive integer")
        weight = shape["weight"]
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("shape.weight must be positive and finite")
    elif "shape" in config:
        raise ValueError("Only D11 supports shape supervision")
    if model == {"name": "unet", "encoder": "resnet34"}:
        return
    if model not in ARCHITECTURES:
        raise ValueError("Expected the baseline or a D1-D11 architecture without pretrained weights")
    if any(config["modules"].values()):
        raise ValueError("D1-D11 require all optional module flags to be disabled")


def build_model(config):
    validate_model_config(config)
    name = config["model"]["name"]
    if name == "unet":
        if config["model"]["encoder"] == "mscan_t":
            from models.unet_variants import MSCANUNet
            return MSCANUNet(skip4=config["model"]["variant"] == "progressive_skip4")
        if "variant" in config["model"]:
            from models.unet_variants import ResNetUNet
            return ResNetUNet(config["modules"], config["model"]["variant"])
        from models.unet import ResearchUNet
        return ResearchUNet(config["modules"], config.get("mixstyle_clustering"))
    if name == "segformer":
        import segmentation_models_pytorch as smp
        from constants import CLASSES
        return smp.Segformer(encoder_name="mit_b1", encoder_weights=None,
                             decoder_segmentation_channels=256, classes=len(CLASSES))
    if name == "segnext":
        from models.segnext import SegNeXtTiny
        return SegNeXtTiny()
    from models.hrnet import HRNetV2
    return HRNetV2(config["model"]["variant"])

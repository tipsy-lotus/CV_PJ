"""Model selection shared by training and checkpoint loading."""

HRNET_VARIANTS = ("standard", "no_exchange", "shallow_ibn")


def validate_model_config(config):
    model = config["model"]
    if model == {"name": "unet", "encoder": "resnet34"}:
        return
    if model not in [
        {"name": "hrnetv2", "encoder": "hrnet_w18", "variant": variant}
        for variant in HRNET_VARIANTS
    ]:
        raise ValueError("Expected unet/resnet34 or an HRNetV2-W18 variant without pretrained weights")
    if any(config["modules"].values()):
        raise ValueError("D1-D3 require all optional module flags to be disabled")


def build_model(config):
    validate_model_config(config)
    if config["model"]["name"] == "unet":
        from models.unet import ResearchUNet
        return ResearchUNet(config["modules"])
    from models.hrnet import HRNetV2
    return HRNetV2(config["model"]["variant"])

"""Model selection shared by training and checkpoint loading."""

HRNET_VARIANTS = ("standard", "no_exchange", "shallow_ibn", "single_prototype", "multi_prototype")
ARCHITECTURES = (
    *({"name": "hrnetv2", "encoder": "hrnet_w18", "variant": v} for v in HRNET_VARIANTS),
    {"name": "segnext", "encoder": "mscan_t"},
    {"name": "segformer", "encoder": "mit_b1"},
)


def validate_model_config(config):
    model = config["model"]
    if model == {"name": "unet", "encoder": "resnet34"}:
        return
    if model not in ARCHITECTURES:
        raise ValueError("Expected the baseline or a D1-D6 architecture without pretrained weights")
    if any(config["modules"].values()):
        raise ValueError("D1-D6 require all optional module flags to be disabled")


def build_model(config):
    validate_model_config(config)
    name = config["model"]["name"]
    if name == "unet":
        from models.unet import ResearchUNet
        return ResearchUNet(config["modules"])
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

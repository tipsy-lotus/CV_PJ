from torch import nn
import segmentation_models_pytorch as smp
from models.boundary_skip import BoundarySkipGate, shallow_boundary_cue
from models.domain import MixStyle

class ResearchUNet(smp.Unet):
    def __init__(self, modules, clustering=None):
        super().__init__(encoder_name="resnet34", encoder_weights=None, classes=4)
        if clustering is not None:
            self.mixstyle = MixStyle(selected_clusters=clustering["clusters"],
                                     cross_cluster=clustering["pairing"] == "cross_cluster")
        else:
            self.mixstyle = MixStyle() if modules["mixstyle"] else nn.Identity()
        self.boundary_head = nn.Conv2d(16, 1, 1) if modules["boundary_head"] else None
        self.skip_gates = (nn.ModuleList(BoundarySkipGate(c) for c in self.encoder.out_channels[1:-1])
                           if modules["boundary_guided_skip"] else None)

    def forward(self, x, cluster_ids=None):
        self.check_input_shape(x)
        # Hooks alter intermediate features before deeper encoder stages consume them.
        hooks = []
        if not isinstance(self.mixstyle, nn.Identity):
            for layer in (self.encoder.layer1, self.encoder.layer2):
                hooks.append(layer.register_forward_hook(lambda module, args, output: self.mixstyle(output, cluster_ids)))
        try:
            features = self.encoder(x)
        finally:
            for hook in hooks:
                hook.remove()
        if self.skip_gates is not None:
            # Keep the raw input and bottleneck unchanged; gate only skip tensors.
            cue = shallow_boundary_cue(features[1])
            skips = [gate(skip, cue) for gate, skip in zip(self.skip_gates, features[1:-1], strict=True)]
            features = [features[0], *skips, features[-1]]
        decoded = self.decoder(features)
        logits = self.segmentation_head(decoded)
        if self.training and self.boundary_head is not None:
            return {"logits": logits, "boundary": self.boundary_head(decoded)}
        return logits

def build_model(config):
    if config["model"] != {"name": "unet", "encoder": "resnet34"}:
        raise ValueError("Unified baseline requires unet/resnet34 without pretrained weights")
    return ResearchUNet(config["modules"], config.get("mixstyle_clustering"))

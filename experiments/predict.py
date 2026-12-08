import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets.data import IMAGE_EXTENSIONS, image_tensor
from experiments.runtime import amp_enabled, device_for, load_model


class TestImages(Dataset):
    def __init__(self, root, size):
        self.paths = sorted(path for path in root.rglob("*") if path.is_file()
                            and path.suffix.lower() in IMAGE_EXTENSIONS)
        self.size = size
        if not self.paths:
            raise ValueError(f"No test images in {root}")
        if len({path.stem for path in self.paths}) != len(self.paths):
            raise ValueError(f"Duplicate image IDs in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as source:
            return image_tensor(source.convert("RGB"), self.size), path.stem, source.height, source.width


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Predict original-size integer masks for Kaggle.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = device_for(args.device)
    model, config = load_model(args.checkpoint, device)
    dataset = TestImages(args.test_dir, config["data"]["size"])
    if args.output.resolve().is_relative_to(args.test_dir.resolve()):
        parser.error("Use an output directory outside the test image directory")
    args.output.mkdir(parents=True, exist_ok=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    for images, ids, heights, widths in tqdm(loader, desc="Kaggle inference"):
        with torch.autocast(device.type, enabled=amp_enabled(config, device)):
            logits = model(images.to(device, non_blocking=True))
        for logit, image_id, height, width in zip(logits, ids, heights.tolist(), widths.tolist()):
            resized = F.interpolate(logit[None].float(), (height, width),
                                    mode="bilinear", align_corners=False)
            mask = resized.argmax(1)[0].to(torch.uint8).cpu().numpy()
            Image.fromarray(mask).save(args.output / f"{image_id}.png")
    print(f"Wrote {len(dataset)} masks to {args.output}")


if __name__ == "__main__":
    main()

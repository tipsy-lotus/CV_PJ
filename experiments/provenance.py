"""Record the environment without collecting credentials or user account details."""
import platform
import shutil
import subprocess
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import torch


def provenance():
    root = Path(__file__).resolve().parents[1]
    commit, dirty = None, None
    if shutil.which("git"):
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              capture_output=True, text=True)
        if head.returncode == 0:
            commit = head.stdout.strip()
            status = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True)
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    packages = {}
    for name in ("torch", "torchvision", "segmentation-models-pytorch", "timm",
                 "numpy", "Pillow", "PyYAML", "scipy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "git_commit": commit, "git_dirty": dirty,
        "python": platform.python_version(), "packages": packages,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "platform": platform.system(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }

"""Record the environment without collecting credentials or user account details."""
import platform
import shutil
import subprocess
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import torch


def git_state(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    commit, dirty = None, None
    if shutil.which("git"):
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if head.returncode == 0:
            commit = head.stdout.strip()
            status = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True, encoding="utf-8", errors="replace")
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return {"git_commit": commit, "git_dirty": dirty}


def training_git_record(process_start, initial, completion):
    """A later checkout must not relabel the code identity recorded at startup."""
    start = process_start.get('git_commit')
    end = completion.get('git_commit')
    return dict(git_commit=start, initial_git_commit=initial.get('git_commit'),
                git_dirty_at_process_start=process_start.get('git_dirty'),
                completion_git_commit=end, completion_git_dirty=completion.get('git_dirty'),
                workspace_head_changed_during_process=(start != end) if start is not None and end is not None else None)


def provenance():
    source = git_state()
    packages = {}
    for name in ("torch", "torchvision", "segmentation-models-pytorch", "timm",
                 "numpy", "Pillow", "PyYAML", "scipy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        **source,
        "python": platform.python_version(), "packages": packages,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "platform": platform.system(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }

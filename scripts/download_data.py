import argparse
import hashlib
import shutil
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import snapshot_download

REPO = "emiliiia/SyntheWorld-Ground-Cover-4Class"


def extract(archive, root):
    with ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe ZIP path: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".part")
            with zip_file.open(member) as source, temporary.open("wb") as stream:
                shutil.copyfileobj(source, stream)
            temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description="Download and unpack the SyntheWorld PNG shards.")
    parser.add_argument("--root", type=Path, default=Path("data/syntheworld"))
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-only", action="store_true", help="Unpack ZIPs already present in root/data")
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.local_only:
        snapshot_download(REPO, repo_type="dataset", revision=args.revision, local_dir=root,
                          allow_patterns=["data/*.zip", "pairs.csv", "class_map.json", "SHA256SUMS"])
    if not (root / "pairs.csv").is_file():
        parser.error(f"Missing manifest in {root}")
    archives = sorted((root / "data").glob("*.zip"))
    if not archives:
        parser.error(f"No archives under {root / 'data'}")
    for archive in archives:
        print(f"Extracting {archive.name}", flush=True)
        extract(archive, root)
    digest = hashlib.sha256((root / "pairs.csv").read_bytes()).hexdigest()
    print(f"Data root: {root} | pairs.csv SHA256: {digest}")


if __name__ == "__main__":
    main()

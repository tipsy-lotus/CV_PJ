"""Content-addressed train-only eight-connected semantic region statistics."""
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label
from tqdm import tqdm
from datasets.data import read_pairs
VERSION = "class-scale-v1"

def build_statistics(root, cache):
    root, cache = Path(root), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    pairs = read_pairs(root)["train"]
    implementation = hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    signature = hashlib.sha256((root / "pairs.csv").read_bytes())
    signature.update(implementation.encode())
    records = []
    all_areas = [[] for _ in range(4)]
    for pair in tqdm(pairs, desc="train statistics", mininterval=5):
        raw = pair.mask.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        signature.update(f"{pair.id}:{digest}".encode())
        target = cache / (hashlib.sha256((implementation+digest).encode()).hexdigest()[:32]+".json")
        if target.exists():
            record = json.loads(target.read_text(encoding="utf-8"))
        else:
            with Image.open(io.BytesIO(raw)) as image:
                a = np.asarray(image)
            if a.ndim != 2 or not np.isin(a, [0,1,2,3,255]).all():
                raise ValueError(f"Invalid mask: {pair.mask}")
            areas = []
            for c in range(4):
                regions, n = label(a == c, structure=np.ones((3,3)))
                areas.append(np.bincount(regions.ravel(), minlength=n+1)[1:].tolist())
            record = dict(shape=list(a.shape), pixels=[int((a==c).sum()) for c in range(4)],
                          ignored=int((a==255).sum()), areas=areas, mask_sha256=digest)
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(record), encoding="utf-8")
            temp.replace(target)
        records.append(dict(id=pair.id, **record))
        for c in range(4):
            all_areas[c].extend(np.asarray(record["areas"][c], dtype=float)/np.prod(record["shape"]))
    pixels = np.asarray([r["pixels"] for r in records], dtype=np.int64)
    presence = pixels > 0
    total = pixels.sum(0)
    weights = (presence / np.maximum(presence.sum(0),1)).sum(1)
    if not weights.any():
        raise ValueError("Training labels are entirely ignored")
    probability = weights / weights.sum()
    sampled = np.random.default_rng(42).choice(len(records),len(records),p=probability)
    thresholds = [np.quantile(a,[.25,.75]).tolist() if len(a) else None for a in all_areas]
    summary = dict(version=VERSION, implementation_sha256=implementation,
        fingerprint=signature.hexdigest(), split="train", samples=len(records),
        pixels=total.tolist(), fractions=(total/max(int(total.sum()),1)).tolist(),
        ignored=sum(r["ignored"] for r in records), image_presence=presence.sum(0).tolist(),
        region_counts=[len(a) for a in all_areas], normalized_area_q25_q75=thresholds,
        area_definition="region pixels / original image pixels; eight-connected semantic regions, not instances",
        old_sampler=dict(min_probability=float(probability.min()),max_probability=float(probability.max()),
            effective_sample_size=float(1/np.square(probability).sum()),
            unique_fraction_seed42=float(len(np.unique(sampled))/len(records)),
            sampled_pixel_fractions=(pixels[sampled].sum(0)/pixels[sampled].sum()).tolist()))
    return summary, records

"""Training-only crop proposals retaining one selected small semantic region."""
import hashlib
import json
from pathlib import Path
import random
import uuid

import numpy as np
from PIL import Image

from datasets.data import SyntheWorld, TRANSPOSE

VERSION = 'target-crop-v1'


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class TargetCropPolicy:
    def __init__(self, cache, manifest, thresholds, minimum, probability=.5, attempts=8):
        self.cache = Path(cache)
        self.manifest, self.thresholds, self.minimum = manifest, thresholds, minimum
        self.probability, self.attempts = probability, attempts
        self.implementation = hashlib.sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest()
        self.cache.mkdir(parents=True, exist_ok=True)

    def candidates(self, mask):
        import scipy
        from scipy.ndimage import label, find_objects
        pixels = np.asarray(mask)
        if pixels.ndim != 2 or not np.isin(pixels, [0, 1, 2, 3, 255]).all():
            raise ValueError('Expected four-class training mask with ignore=255')
        binding = dict(version=VERSION, implementation=self.implementation, manifest=self.manifest,
                       label_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(), shape=list(pixels.shape),
                       thresholds=self.thresholds, minimum=self.minimum, scipy=scipy.__version__)
        key = content_hash(binding)
        path = self.cache / (key + '.json')
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['binding'] != binding or saved['payload_sha256'] != content_hash(saved['boxes']):
                raise ValueError('Target crop cache corrupted; preserve it and inspect')
            return saved['boxes'], True
        boxes = []
        for cls in range(1, 4):
            if self.thresholds[cls] is None:
                continue
            components, count = label(pixels == cls, np.ones((3, 3)))
            areas = np.bincount(components.ravel(), minlength=count + 1)
            slices = find_objects(components)
            for index, bounds in enumerate(slices, 1):
                if bounds is not None and self.minimum <= areas[index] / pixels.size <= self.thresholds[cls][0]:
                    ys, xs = bounds
                    boxes.append([xs.start, ys.start, xs.stop, ys.stop, cls, int(areas[index])])
        value = dict(binding=binding, boxes=boxes, payload_sha256=content_hash(boxes))
        temporary = self.cache / (uuid.uuid4().hex + '.tmp')
        temporary.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
        temporary.replace(path)
        return boxes, False

    @staticmethod
    def uniform_box(size, minimum):
        width, height = size
        scale = random.uniform(minimum, 1)
        cw, ch = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = random.randint(0, width - cw), random.randint(0, height - ch)
        return (left, top, left + cw, top + ch)

    def draw(self, mask, minimum):
        """Called only after the unchanged 50% crop gate; uniform mix stays explicit."""
        if self.probability == 0 or random.random() >= self.probability:
            return self.uniform_box(mask.size, minimum), dict(mode='uniform')
        boxes, hit = self.candidates(mask)
        if not boxes:
            return self.uniform_box(mask.size, minimum), dict(mode='no_target_uniform', cache_hit=hit)
        target = random.choice(boxes)  # Uniform among eligible regions, without class-frequency weights.
        x0, y0, x1, y1, cls, area = target
        width, height = mask.size
        for attempt in range(1, self.attempts + 1):
            scale = random.uniform(minimum, 1)
            cw, ch = max(1, round(width * scale)), max(1, round(height * scale))
            low_x, high_x = max(0, x1 - cw), min(x0, width - cw)
            low_y, high_y = max(0, y1 - ch), min(y0, height - ch)
            if low_x <= high_x and low_y <= high_y:
                left, top = random.randint(low_x, high_x), random.randint(low_y, high_y)
                return (left, top, left + cw, top + ch), dict(mode='guided', target=target, attempts=attempt, cache_hit=hit)
        return (0, 0, width, height), dict(mode='infeasible_full_image', target=target, attempts=self.attempts, cache_hit=hit)


class RetainingCropDataset(SyntheWorld):
    def __init__(self, pairs, size, *, policy, **kwargs):
        super().__init__(pairs, size, **kwargs)
        self.policy = policy
        self.last_crop = None

    def augment(self, image, mask):
        if self.policy.probability == 0:
            return super().augment(image, mask)
        self.last_crop = dict(mode='no_crop', box=[0, 0, image.width, image.height])
        if random.random() < .5:
            box, info = self.policy.draw(mask, self.crop_min_scale)
            self.last_crop = dict(info, box=list(box))
            image, mask = image.crop(box), mask.crop(box)
        for operation in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
            if random.random() < .5:
                image, mask = image.transpose(operation), mask.transpose(operation)
        turns = random.randrange(4)
        if turns:
            operation = TRANSPOSE[turns - 1]
            image, mask = image.transpose(operation), mask.transpose(operation)
        return image, mask


def build_training_dataset(pairs, config):
    data = config['data']
    kwargs = dict(crop_min_scale=data['crop_min_scale'], color_jitter=config['modules']['color_jitter'])
    options = config.get('target_crop', {})
    if not options.get('enabled', False):
        dataset = SyntheWorld(pairs, data['size'], **kwargs)
    else:
        evaluation = config['evaluation']
        policy = TargetCropPolicy(options['cache'], data['manifest_sha256'], evaluation['region_thresholds'],
                                  evaluation['region_min_area'], options['guided_probability'], options['max_attempts'])
        dataset = RetainingCropDataset(pairs, data['size'], policy=policy, **kwargs)
    from datasets.context_scale import wrap_context_scale
    return wrap_context_scale(dataset, config)

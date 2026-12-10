import csv
import numpy as np
from PIL import Image
import pytest

from scripts.submit_kaggle import encode_rle
from scripts.watch_submission import validate_submission


def fixture_files(tmp_path):
    masks = tmp_path / 'masks'
    masks.mkdir()
    image = tmp_path / 'input.png'
    Image.new('RGB', (2, 2)).save(image)
    target = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    Image.fromarray(target).save(masks / 'sample.png')
    rows = [[f'sample_{cls}', cls, encode_rle(target == cls)] for cls in range(4)]
    return masks, {'sample': image}, rows


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'class', 'predicted'])
        writer.writerows(rows)


def test_submission_round_trip(tmp_path):
    masks, images, rows = fixture_files(tmp_path)
    path = tmp_path / 'submission.csv'
    write_csv(path, rows)
    result = validate_submission(path, masks, images)
    assert result['images'] == 1 and result['rows'] == 4
    assert result['all_rle_round_trips']


@pytest.mark.parametrize('corruption', ['range', 'duplicate', 'wrong_pixel', 'missing'])
def test_invalid_submission_is_rejected(tmp_path, corruption):
    masks, images, rows = fixture_files(tmp_path)
    if corruption == 'range':
        rows[0][2] = '5 1'
    elif corruption == 'duplicate':
        rows.append(rows[0])
    elif corruption == 'wrong_pixel':
        rows[0][2] = '2 1'
    else:
        rows.pop()
    path = tmp_path / 'submission.csv'
    write_csv(path, rows)
    with pytest.raises(ValueError):
        validate_submission(path, masks, images)

import pytest
from PIL import Image

from scripts.validate_manual_submission import validate
from tests.test_submission_watcher import fixture_files, write_csv


def test_manual_validator_reuses_original_dimensions_and_rle(tmp_path):
    masks, images, rows=fixture_files(tmp_path)
    test_dir=tmp_path/'images';test_dir.mkdir()
    Image.open(images['sample']).save(test_dir/'sample.png')
    csv_path=tmp_path/'submission.csv';write_csv(csv_path,rows)
    result=validate(csv_path,masks,test_dir,1)
    assert result['rows']==4 and result['original_dimensions'] and result['all_rle_round_trips']
    with pytest.raises(ValueError,match='count'):validate(csv_path,masks,test_dir,946)


def test_manual_validator_rejects_extraneous_masks(tmp_path):
    masks, images, rows=fixture_files(tmp_path)
    test_dir=tmp_path/'images';test_dir.mkdir()
    Image.open(images['sample']).save(test_dir/'sample.png')
    Image.open(images['sample']).save(masks/'unexpected.png')
    csv_path=tmp_path/'submission.csv';write_csv(csv_path,rows)
    with pytest.raises(ValueError,match='Mask IDs'):validate(csv_path,masks,test_dir,1)

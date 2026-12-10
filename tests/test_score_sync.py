import base64
import hashlib
import json

import pytest

from scripts.sync_remote_score import save_bundle


def bundle(ref=42):
    documents = {
        'kaggle_upload_status.json': {'state': 'scored', 'submission_ref': 42},
        'kaggle_score.json': {'ref': ref, 'status': 'COMPLETE', 'privateScore': '0.6'},
    }
    result = {}
    for name, value in documents.items():
        data = json.dumps(value).encode()
        result[name] = {'base64': base64.b64encode(data).decode(),
                        'sha256': hashlib.sha256(data).hexdigest()}
    return result


def test_verified_score_receipt_can_be_synced_without_uploader(tmp_path):
    assert save_bundle(tmp_path, bundle()) == 'scored'
    assert json.loads((tmp_path / 'kaggle_score.json').read_text())['ref'] == 42


@pytest.mark.parametrize('problem', ['mismatched_ref', 'tampered_digest', 'unexpected_file'])
def test_bad_score_bundle_does_not_replace_local_receipt(tmp_path, problem):
    value = bundle(ref=43 if problem == 'mismatched_ref' else 42)
    if problem == 'tampered_digest':
        value['kaggle_score.json']['sha256'] = '0' * 64
    elif problem == 'unexpected_file':
        value['../outside.json'] = value['kaggle_score.json']
    with pytest.raises(ValueError):
        save_bundle(tmp_path, value)
    assert not (tmp_path / 'kaggle_upload_status.json').exists()

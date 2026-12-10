from urllib.parse import urlsplit

import pytest

from scripts.kaggle_ipv4_cli import preferred_storage_url
from scripts.upload_finished_submission import sanitize_cli_text


def test_resumable_session_changes_only_documented_google_host():
    url = 'https://www.googleapis.com/upload/storage/v1/b/example/o?uploadType=resumable&upload_id=opaque%2Bexample'
    result = preferred_storage_url(url)
    assert urlsplit(result).hostname == 'storage.googleapis.com'
    assert urlsplit(result).path == urlsplit(url).path
    assert urlsplit(result).query == urlsplit(url).query


@pytest.mark.parametrize('url', [
    'https://www.googleapis.com/upload/storage/v1/b/example/o?upload_id=opaque&X-Goog-Signature=example',
    'https://www.googleapis.com/upload/storage/v1/b/example/o',
    'https://www.googleapis.com/storage/v1/b/example/o?upload_id=opaque',
    'http://www.googleapis.com/upload/storage/v1/b/example/o?upload_id=opaque',
    'https://www.googleapis.com/upload/storage/v1/b/example/o?upload_id=one&upload_id=two',
    'https://www.googleapis.com/upload/storage/v1/b/example/o?upload_id=one&upload_id=',
])
def test_signed_or_unrecognized_urls_are_never_rewritten(url):
    with pytest.raises(ValueError):
        preferred_storage_url(url)


def test_already_preferred_or_other_hosts_remain_unchanged():
    for url in ('https://storage.googleapis.com/upload/storage/v1/b/example/o?upload_id=opaque',
                'https://example.org/object?signature=example'):
        assert preferred_storage_url(url) == url


def test_receipts_hide_api_keys_and_resumable_session_credentials():
    text = 'key=example-api-key https://storage.googleapis.com/path?upload_id=private-session&other=keep&X-Goog-Signature=private-signature'
    safe = sanitize_cli_text(text, 'example-api-key')
    assert all(value not in safe for value in ('example-api-key', 'private-session', 'private-signature'))
    assert 'other=keep' in safe


def test_redaction_keeps_submission_ref_parseable():
    assert sanitize_cli_text('Submission ref: 42\n') == 'Submission ref: 42\n'

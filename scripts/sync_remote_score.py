"""Download server upload receipts and scores without granting upload authority."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import time

from scripts.watch_submission import atomic_json


FILES = ('kaggle_upload_status.json', 'kaggle_score.json', 'kaggle_submit_receipt.txt')
TERMINAL = {'scored', 'scoring_failed', 'manual_review_required', 'needs_attention'}


def save_bundle(folder, bundle):
    decoded = {}
    for name, item in bundle.items():
        if name not in FILES:
            raise ValueError('Unexpected score artifact')
        data = base64.b64decode(item['base64'], validate=True)
        if len(data) > 1024 * 1024 or hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError('Invalid score artifact digest or size')
        decoded[name] = data
    ledger = json.loads(decoded.get('kaggle_upload_status.json', b'{}'))
    score = json.loads(decoded.get('kaggle_score.json', b'{}'))
    if score and int(score['ref']) != int(ledger.get('submission_ref', -1)):
        raise ValueError('Score does not match the uploaded submission reference')
    if ledger.get('state') == 'scored' and not score:
        raise ValueError('Scored state is missing its score record')
    for name, data in decoded.items():
        path = folder / name
        partial = path.with_suffix('.sync.tmp')
        partial.write_bytes(data)
        partial.replace(path)
    atomic_json(folder / 'score_download_manifest.json', {
        'files': {name: {'sha256': item['sha256']} for name, item in bundle.items()},
        'state': ledger.get('state', 'waiting_for_server_uploader'),
        'submission_ref': ledger.get('submission_ref'),
    })
    return ledger.get('state')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--remote-run', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=60)
    args = parser.parse_args()
    remote = PurePosixPath(args.remote_run)
    if not re.fullmatch(r'[A-Za-z0-9_.@-]+', args.host) or not remote.is_absolute() or '..' in remote.parts:
        raise ValueError('Invalid SSH host or remote run path')
    args.output.mkdir(parents=True, exist_ok=True)
    # Python is sent over stdin: user paths never become executable shell text.
    code = (
        'import pathlib,json,hashlib,base64\n'
        f'folder=pathlib.Path({str(remote)!r})\n'
        'result={}\n'
        f'for name in {FILES!r}:\n'
        ' p=folder/name\n'
        ' if p.is_file():\n'
        '  if p.stat().st_size > 1048576: raise ValueError("Oversized receipt")\n'
        '  data=p.read_bytes()\n'
        '  result[name]=dict(base64=base64.b64encode(data).decode(),sha256=hashlib.sha256(data).hexdigest())\n'
        'print(json.dumps(result))\n'
    )
    hidden = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else {}
    previous = None
    while True:
        try:
            result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                                     args.host, 'python3', '-'], input=code,
                                    capture_output=True, text=True, timeout=45, **hidden)
            if result.returncode:
                raise ConnectionError('Unable to read server score artifacts')
            state = save_bundle(args.output, json.loads(result.stdout))
            if state != previous:
                print(json.dumps({'server_upload_state': state}), flush=True)
                previous = state
            if state in TERMINAL:
                return
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
            # Retrying reads is safe; this module never sends a Kaggle POST.
            print(json.dumps({'sync_error_type': type(error).__name__}), flush=True)
        time.sleep(max(args.poll_seconds, 10))


if __name__ == '__main__':
    main()

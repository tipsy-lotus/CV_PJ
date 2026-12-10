"""Pull verified finished-run artifacts over key-authenticated SSH, then exit."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time
from datetime import datetime, timezone

from scripts.watch_submission import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--remote-run', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=60)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.@-]+', args.host):
        raise ValueError('Invalid SSH host')
    remote = PurePosixPath(args.remote_run)
    if not remote.is_absolute() or '..' in remote.parts:
        raise ValueError('Expected absolute remote run directory')
    args.output.mkdir(parents=True, exist_ok=True)
    # Keep one downloader per run, including across separate Windows shells.
    lock = (args.output / '.sync.lock').open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            lock.write(b'1')
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('Another sync client already owns this run')
    status_file = args.output / 'sync_status.json'
    last_stage = None
    hidden = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else {}

    def state(stage, **extra):
        value = dict(state=stage, sync_pid=os.getpid(), remote_run=str(remote),
                     updated_utc=datetime.now(timezone.utc).isoformat())
        value.update(extra)
        atomic_json(status_file, value)
        nonlocal last_stage
        if stage != last_stage:
            print(json.dumps(value), flush=True)
            last_stage = stage

    while True:
        try:
            result = subprocess.run(
                ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', args.host,
                 'cat -- ' + shlex.quote(str(remote / 'postprocess_status.json'))],
                capture_output=True, text=True, timeout=40, **hidden,
            )
            if result.returncode:
                state('waiting_for_connection_or_server_state', detail=result.stderr.strip()[-500:])
            else:
                info = json.loads(result.stdout)
                atomic_json(args.output / 'remote_status_latest.json', info)
                if info['state'] == 'failed':
                    state('server_postprocess_failed', detail=info.get('error'))
                    return
                if info['state'] == 'ready':
                    files = info['artifacts']
                    names = [PurePosixPath(item['path']).name for item in files]
                    if len(set(names)) != len(names):
                        raise ValueError('Duplicate artifact basenames')
                    for item in files:
                        path = PurePosixPath(item['path'])
                        if not path.is_relative_to(remote):
                            raise ValueError('Artifact is outside the authorized run')
                        destination = args.output / path.name
                        if destination.exists() and digest(destination) == item['sha256']:
                            continue
                        state('downloading', filename=path.name)
                        partial = destination.with_suffix(destination.suffix + '.partial')
                        subprocess.run(
                            ['scp', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                             f'{args.host}:{path}', str(partial)], check=True, timeout=1800, **hidden,
                        )
                        if partial.stat().st_size != item['bytes'] or digest(partial) != item['sha256']:
                            raise ValueError('Downloaded artifact failed integrity check')
                        partial.replace(destination)
                    atomic_json(args.output / 'download_manifest.json', info)
                    state('completed', files=names, all_sha256_verified=True)
                    return
                state('following_server', server_state=info['state'],
                      completed_epochs=info.get('completed_epochs'))
        except Exception as error:
            state('retrying', detail=f'{type(error).__name__}: {error}')
        time.sleep(max(args.poll_seconds, 10))


if __name__ == '__main__':
    main()

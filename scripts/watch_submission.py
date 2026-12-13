"""Wait for one existing run to finish, then predict and validate its submission."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    # Preserve the old JSON until replacement succeeds; a held Windows reader
    # can temporarily deny replacement. Separate writers never share a temp.
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(31):
        try:
            temp.replace(path)
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in {5, 32, 33} or attempt == 30:
                raise
            time.sleep(min(.2, .02 * 2**min(attempt, 4)))


def training_processes():
    """DataLoader forks share the command line: keep only their root process."""
    if os.name == 'nt':
        return windows_training_processes()
    processes = {}
    for directory in Path('/proc').glob('[0-9]*'):
        try:
            if directory.stat().st_uid != os.getuid():
                continue
            args = (directory / 'cmdline').read_bytes().decode().split('\0')
            if not any(args[i:i+2] == ['-m', 'experiments.train'] for i in range(len(args)-1)):
                continue
            status = (directory / 'status').read_text()
            parent = int(next(line.split()[1] for line in status.splitlines() if line.startswith('PPid:')))
            processes[int(directory.name)] = parent
        except (OSError, StopIteration, ValueError, UnicodeError):
            continue
    return sorted(pid for pid, parent in processes.items() if parent not in processes)


def windows_training_processes():
    command = ("@(Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | "
               "Where-Object { $_.CommandLine -match '-m\\s+experiments\\.train(\\s|$)' } | "
               "Select-Object ProcessId,ParentProcessId) | ConvertTo-Json -Compress")
    result = subprocess.run(['powershell.exe', '-NoProfile', '-Command', command],
                            capture_output=True, text=True, timeout=30,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError('Cannot verify Windows training processes; do not assume GPU idle')
    rows = json.loads(result.stdout) if result.stdout.strip() else []
    if isinstance(rows, dict):
        rows = [rows]
    parents = {int(row['ProcessId']):int(row['ParentProcessId']) for row in rows}
    return sorted(pid for pid, parent in parents.items() if parent not in parents)


def evaluate_completed(repo, run, state):
    """Delegate frozen validation and fixed error examples to existing entry points."""
    import yaml
    config = yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))
    final = json.loads((run/'final_results.json').read_text(encoding='utf-8'))
    checkpoint = run/'best_checkpoint.pth'
    sha = digest(checkpoint)
    binding = run/'evaluation_checkpoint_binding.json'
    if binding.exists():
        if json.loads(binding.read_text())['checkpoint_sha256'] != sha:
            raise ValueError('Checkpoint changed after independent evaluation began')
    else:
        atomic_json(binding, dict(checkpoint_sha256=sha, best_epoch=final['best_epoch']))
    output = run/'evaluation_verified.json'
    hidden = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else {}
    if not output.exists():
        state('evaluating_best_checkpoint')
        subprocess.run([sys.executable, '-u', '-m', 'experiments.evaluate', '--checkpoint', str(checkpoint),
                        '--device', 'cuda', '--workers', str(config['training']['workers']),
                        '--output', str(output)], cwd=repo, check=True, **hidden)
    result = json.loads(output.read_text(encoding='utf-8'))
    if result['validation_count'] != 6020:
        raise ValueError('Independent evaluation must use all 6020 validation images')
    difference = abs(result['clean']['mean_dice']-final['best_mean_dice'])
    if difference > 1e-6 or digest(checkpoint) != sha:
        raise ValueError('Independent evaluation disagrees with selected checkpoint')
    exact = {k:v for k,v in final['validation'].items() if k != 'loss'} == result['clean']
    atomic_json(run/'independent_evaluation_audit.json', dict(validation_count=6020,
        checkpoint_sha256=sha, mean_dice_absolute_difference=difference,
        all_common_metrics_exact=exact, best_epoch=final['best_epoch']))
    if (run/'STOP_AFTER_EPOCH').exists():
        return
    error_binding = run/'error_analysis_ready.json'
    if not error_binding.exists():
        error_dir = run/'validation_errors_32'
        if error_dir.exists():
            error_dir = run/('validation_errors_32_attempt_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
        state('analyzing_fixed_validation_errors')
        subprocess.run([sys.executable, '-u', '-m', 'scripts.error_analysis', '--checkpoint', str(checkpoint),
                        '--data-root', str(config['data']['root']), '--device', 'cuda', '--limit', '32',
                        '--output', str(error_dir)], cwd=repo, check=True, **hidden)
        atomic_json(error_binding, dict(directory=str(error_dir), checkpoint_sha256=sha,
            analysis_sha256=digest(error_dir/'analysis.json'), samples=32))


def validate_submission(csv_path, masks, images):
    import numpy as np
    from PIL import Image
    expected = {(stem, cls) for stem in images for cls in range(4)}
    seen = set()
    csv.field_size_limit(20000000)
    cached_stem, mask = None, None
    with csv_path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['id', 'class', 'predicted']:
            raise ValueError('Unexpected submission header')
        for row in reader:
            stem, _, suffix = row['id'].rpartition('_')
            cls = int(row['class'])
            key = (stem, cls)
            if suffix != str(cls) or key not in expected or key in seen:
                raise ValueError('Unexpected or duplicate prediction ID')
            seen.add(key)
            if stem != cached_stem:
                with Image.open(images[stem]) as source:
                    size = source.size
                with Image.open(masks / (stem + '.png')) as source:
                    mask = np.array(source)
                if mask.dtype != np.uint8 or mask.ndim != 2 or mask.shape != (size[1], size[0]) or mask.max() > 3:
                    raise ValueError('Invalid prediction shape or class IDs')
                cached_stem = stem
            values = np.asarray(row['predicted'].split(), dtype=np.int64)
            if len(values) % 2:
                raise ValueError('Odd RLE token count')
            starts, lengths = values[::2] - 1, values[1::2]
            if (np.any(starts < 0) or np.any(lengths <= 0) or np.any(starts + lengths > mask.size)
                    or np.any(starts[1:] < starts[:-1] + lengths[:-1])):
                raise ValueError('Invalid RLE ranges')
            decoded = np.zeros(mask.size, dtype=bool)
            for start, length in zip(starts, lengths):
                decoded[start:start+length] = True
            if not np.array_equal(decoded.reshape(mask.shape), mask == cls):
                raise ValueError('RLE round trip disagrees with PNG')
    if seen != expected:
        raise ValueError('Missing prediction rows')
    return dict(images=len(images), rows=len(seen), original_dimensions=True,
                all_rle_round_trips=True, submission_sha256=digest(csv_path), bytes=csv_path.stat().st_size)


def finish(repo, run, test_dir, expected_images, state):
    import torch
    import yaml
    config = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
    final = json.loads((run / 'final_results.json').read_text(encoding='utf-8'))
    with (run / 'metrics.csv').open(newline='') as stream:
        history = list(csv.DictReader(stream))
    if len(history) != config['training']['epochs'] or len(history) > 40:
        raise ValueError('Run does not match authorized completed epoch budget')
    if abs(max(float(row['mean_dice']) for row in history) - final['best_mean_dice']) > 1e-10:
        raise ValueError('Best metric disagrees with history')
    checkpoint = run / 'best_checkpoint.pth'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload['epoch'] != final['best_epoch'] or payload['config'] != config:
        raise ValueError('Best checkpoint metadata mismatch')
    del payload
    images = {path.stem: path for path in test_dir.iterdir() if path.is_file()
              and path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp', '.bmp'}}
    if len(images) != expected_images:
        raise ValueError('Unexpected test image count')
    attempt = run / 'kaggle_submission' / datetime.now(timezone.utc).strftime('attempt_%Y%m%d_%H%M%S')
    attempt.mkdir(parents=True, exist_ok=False)
    masks, output = attempt / 'masks', attempt / 'submission.csv'
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    state('predicting', attempt=str(attempt))
    subprocess.run([sys.executable, '-u', '-m', 'experiments.predict', '--checkpoint', str(checkpoint),
                    '--test-dir', str(test_dir), '--output', str(masks), '--batch-size', '4',
                    '--workers', '0', '--device', 'cuda'], cwd=repo, env=env, check=True)
    state('encoding', attempt=str(attempt))
    subprocess.run([sys.executable, '-m', 'scripts.submit_kaggle', '--masks', str(masks),
                    '--output', str(output)], cwd=repo, env=env, check=True)
    state('validating', attempt=str(attempt))
    validation = validate_submission(output, masks, images)
    validation.update(best_epoch=final['best_epoch'], checkpoint_sha256=digest(checkpoint),
                      score=None, note='Generated and validated; not uploaded to Kaggle')
    validation_path = attempt / 'submission_validation.json'
    atomic_json(validation_path, validation)
    paths = [output, validation_path, checkpoint, run / 'last_checkpoint.pth',
             run / 'config.yaml', run / 'environment.json', run / 'metrics.csv',
             run / 'final_results.json', run / 'train.log']
    if (run / 'resume_environment.json').exists():
        paths.append(run / 'resume_environment.json')
    artifacts = [dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size) for path in paths]
    ready = dict(run_dir=str(run), validation=validation, artifacts=artifacts)
    atomic_json(run / 'submission_ready.json', ready)
    state('ready', **ready)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--test-dir', type=Path, required=True)
    parser.add_argument('--expected-images', type=int, default=946)
    parser.add_argument('--poll-seconds', type=int, default=60)
    parser.add_argument('--evaluate', action='store_true', help='Independently evaluate the selected weights and save 32 fixed validation examples')
    args = parser.parse_args()
    repo = args.repo.resolve()
    run = (repo / args.run_dir).resolve()
    if not run.is_relative_to(repo / 'outputs') or not (run / 'config.yaml').is_file():
        raise ValueError('Expected existing project output directory')
    lock = (run / '.submission_watch.lock').open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            lock.write(b'1'); lock.flush(); lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('A submission watcher already owns this run')
    last = {}

    def state(stage, **extra):
        value = dict(state=stage, run_dir=str(run), watcher_pid=os.getpid(),
                     updated_utc=datetime.now(timezone.utc).isoformat())
        value.update(extra)
        atomic_json(run / 'postprocess_status.json', value)
        if stage != last.get('stage') or extra.get('completed_epochs') != last.get('epoch'):
            print(json.dumps(value), flush=True)
        last.update(stage=stage, epoch=extra.get('completed_epochs'))

    try:
        while True:
            if (run / 'submission_ready.json').exists():
                state('ready', **json.loads((run / 'submission_ready.json').read_text()))
                return
            processes = training_processes()
            if (run/'STOP_AFTER_EPOCH').exists() and not processes:
                state('paused_checkpoint_saved')
                return
            if (run / 'final_results.json').exists() and not processes:
                if args.evaluate:
                    evaluate_completed(repo, run, state)
                if (run/'STOP_AFTER_EPOCH').exists():
                    state('paused_checkpoint_saved')
                    return
                finish(repo, run, args.test_dir.resolve(), args.expected_images, state)
                return
            history = []
            if (run / 'metrics.csv').exists():
                with (run / 'metrics.csv').open(newline='') as stream:
                    history = list(csv.DictReader(stream))
            stage = 'waiting_for_training' if processes else 'training_not_running'
            state(stage, training_pids=processes, completed_epochs=len(history),
                  last_metrics=history[-1] if history else None)
            time.sleep(max(args.poll_seconds, 10))
    except Exception as error:
        state('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()

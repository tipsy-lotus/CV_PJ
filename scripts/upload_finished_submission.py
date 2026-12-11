"""One authorized Kaggle upload after verified artifacts; never blindly retry POST."""
import argparse
import csv
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone

import yaml
from scripts.watch_submission import atomic_json, digest


def sanitize_cli_text(text, api_key=None):
    if api_key:
        text = text.replace(api_key, '<redacted>')
    # A resumable upload session URI also grants access; keep it out of receipts.
    return re.sub(r'([?&](?:upload_id|x-goog-signature|x-goog-credential|googleaccessid|signature|access_token|token)=)[^&\s\'"<>]+',
                  r'\1<redacted>', text, flags=re.IGNORECASE)


def matches_for_run(rows, run, marker):
    """One experiment may not produce a second submission under a changed CSV hash."""
    prefix = f"CV_PJ|{run}|"
    run_rows = [row for row in rows if prefix in (row.get('description') or '')]
    matches = [row for row in run_rows if marker in (row.get('description') or '')]
    if len(run_rows) > 1 or (run_rows and len(matches) != 1):
        raise ValueError('Experiment already has an ambiguous or different-hash submission; no automatic upload')
    return matches


def submission_identity(authorization):
    if 'research_method' in authorization and 'submission_prefix' not in authorization:
        raise ValueError('Research methods require an explicit submission filename prefix')
    method = authorization.get('research_method', 'C1b mild weighted CE')
    prefix = authorization.get('submission_prefix', 'C1b_mild_ce')
    if (not isinstance(method, str) or not method.strip() or len(method) > 80
            or any(ord(char) < 32 for char in method)
            or not isinstance(prefix, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', prefix)):
        raise ValueError('Invalid research submission identity')
    return method, prefix


def validate_research_config(config):
    """Exact config hash is required separately; also enforce the C-only phase."""
    from experiments.config import validate_config, validate_target_crop
    validate_target_crop(config)
    allowed = {'weighted_ce', 'class_aware_sampling', 'scale_aware_sampling', 'csas'}
    forbidden = {'color_jitter', 'mixstyle', 'fourier_style_mix', 'adaptive_style',
                 'boundary_head', 'boundary_guided_skip'}
    modules = config['modules']
    if set(modules) != allowed | forbidden or any(type(v) is not bool for v in modules.values()):
        raise ValueError('Expected complete boolean C-only module configuration')
    if any(modules[name] for name in forbidden):
        raise ValueError('A/B modules are outside this phase authorization')
    context = config.get('context_scale', {})
    if not isinstance(context, dict):
        raise ValueError('context_scale must be a mapping')
    consistency = config.get('scale_consistency', {})
    if not isinstance(consistency, dict):
        raise ValueError('scale_consistency must be a mapping')
    if context or consistency:
        validate_config(config)
    training, data = config['training'], config['data']
    if (training.get('batch_size') != 8 or training.get('workers') != 4
            or training.get('amp') is not True or training.get('warmup_epochs') != 3
            or training.get('learning_rate') != .0003 or training.get('weight_decay') != .0001
            or data.get('size') != 512):
        raise ValueError('Shared phase training settings changed')
    scale = data.get('crop_min_scale', .8)
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError('Invalid crop scale')
    crop = config.get('target_crop', {})
    retaining = crop.get('enabled', False) and crop.get('guided_probability', 0) > 0
    context = config.get('context_scale', {})
    shrinking = (context.get('enabled', False) and context.get('probability', 0) > 0
                 and context.get('min_scale', 1) < 1)
    consistent = (consistency.get('enabled', False) and consistency.get('probability', 0) > 0
                  and consistency.get('weight', 0) > 0 and consistency.get('scale', 1) < 1)
    if not any(modules[name] for name in allowed) and scale == .8 and not retaining and not shrinking and not consistent:
        raise ValueError('Baseline repetition is outside this phase authorization')


def original_recovery_queue_stopped(authorization, proof):
    pids = [proof.get(name) for name in ('original_cli_pid', 'original_uploader_pid')]
    if any(type(pid) is not int or pid < 1 for pid in pids):
        return False
    if authorization.get('execution_location') == 'server':
        return all(not (Path('/proc') / str(pid)).exists() for pid in pids)
    if (authorization.get('recovery_from_remote_server') is not True
            or proof.get('original_upload_queue_revoked') is not True):
        return False
    host = authorization.get('recovery_remote_host', '')
    remote_auth = PurePosixPath(authorization.get('recovery_remote_authorization', ''))
    if not re.fullmatch(r'[A-Za-z0-9_.@-]+', host) or not remote_auth.is_absolute() or '..' in remote_auth.parts:
        return False
    code = (
        'import pathlib,json\n'
        f'auth=json.loads(pathlib.Path({str(remote_auth)!r}).read_text())\n'
        f'absent=all(not (pathlib.Path("/proc")/str(pid)).exists() for pid in {pids!r})\n'
        'print(json.dumps(dict(revoked=auth.get("user_authorized") is False,original_processes_absent=absent)))\n'
    )
    hidden = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else {}
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                                 host, 'python3', '-'], input=code, capture_output=True,
                                text=True, timeout=40, **hidden)
        value = json.loads(result.stdout) if result.returncode == 0 else {}
        return value.get('revoked') is True and value.get('original_processes_absent') is True
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def verified_pre_submission_recovery(folder, authorization, ledger, sha, size):
    """Only recover a proven zero-byte transport abort, never an unknown POST."""
    if (ledger.get('upload_attempts') != 1 or ledger.get('transport_recoveries_used', 0)
            or ledger.get('submission_ref') or ledger.get('csv_sha256') != sha):
        return False
    filename = authorization.get('transport_recovery_proof')
    if filename != 'pre_submission_transport_proof.json':
        return False
    path = folder / filename
    if not path.is_file() or digest(path) != authorization.get('transport_recovery_proof_sha256'):
        return False
    proof = json.loads(path.read_text())
    if (proof.get('run') != folder.name or proof.get('csv_sha256') != sha
            or proof.get('csv_bytes') != size or proof.get('observed_csv_positions') != [0]
            or not 0 <= proof.get('process_rchar', size) < size
            or proof.get('official_kaggle_version') != '2.2.5'
            or proof.get('original_cli_stopped_before_csv_read') is not True
            or proof.get('original_uploader_exited') is not True
            or proof.get('kaggle_history_verified_empty_after_stop') is not True
            or proof.get('ipv4_transport_preflight_passed') is not True):
        return False
    if not original_recovery_queue_stopped(authorization, proof):
        return False
    original = proof.get('original_ledger', {})
    return (original.get('upload_attempts') == 1 and not original.get('submission_ref')
            and original.get('csv_sha256') == sha)


def ready_csv(folder, authorization):
    if not authorization.get('user_authorized') or authorization.get('max_new_submissions') != 1:
        raise ValueError('A single explicit upload authorization is required')
    if folder.name != authorization['allowed_run']:
        raise ValueError('Run is outside the upload authorization')
    native = authorization.get('execution_location') in {'server', 'local_native'}
    path_type = Path if authorization.get('execution_location') == 'local_native' else PurePosixPath
    if native:
        manifest = json.loads((folder / 'submission_ready.json').read_text(encoding='utf-8'))
        # Native artifacts have never passed through the download verifier.
        # Verify every file locally, including config and checkpoint, before POST.
        for item in manifest['artifacts']:
            artifact = Path(item['path']).resolve()
            if not artifact.is_relative_to(folder.resolve()):
                raise ValueError('Artifact escapes authorized server run')
            if artifact.stat().st_size != item['bytes'] or digest(artifact) != item['sha256']:
                raise ValueError('Server artifact digest mismatch')
    else:
        sync = json.loads((folder / 'sync_status.json').read_text(encoding='utf-8'))
        if sync.get('state') != 'completed' or not sync.get('all_sha256_verified'):
            raise ValueError('Download is not fully verified')
        manifest = json.loads((folder / 'download_manifest.json').read_text(encoding='utf-8'))
    if path_type(manifest['run_dir']).name != folder.name:
        raise ValueError('Manifest run identity mismatch')
    artifacts = [item for item in manifest['artifacts']
                 if path_type(item['path']).name == 'submission.csv']
    if len(artifacts) != 1:
        raise ValueError('Expected exactly one submission artifact')
    path = Path(artifacts[0]['path']) if native else folder / 'submission.csv'
    validation_path = path.parent / 'submission_validation.json' if native else folder / 'submission_validation.json'
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    if validation != manifest['validation']:
        raise ValueError('Submission validation report mismatch')
    if (validation.get('images') != 946 or validation.get('rows') != 3784
            or not validation.get('all_rle_round_trips')):
        raise ValueError('Expected fully validated 946-image submission')
    actual = digest(path)
    if actual != validation['submission_sha256']:
        raise ValueError('CSV digest mismatch')
    if len(artifacts) != 1 or artifacts[0]['sha256'] != actual:
        raise ValueError('CSV is absent from the verified artifact list')
    config = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))
    if (native or authorization.get('research_method')) and digest(folder / 'config.yaml') != authorization.get('config_sha256'):
        raise ValueError('Server configuration was not authorized')
    if (config['model'] != {'name': 'unet', 'encoder': 'resnet34'}
            or config['training']['epochs'] != 40 or config['experiment']['seed'] != 42):
        raise ValueError('Unexpected experiment configuration')
    if authorization.get('research_method'):
        submission_identity(authorization)
        validate_research_config(config)
    elif not config['modules']['weighted_ce'] or sum(config['modules'].values()) != 1:
        raise ValueError('Legacy single-run authorization is restricted to C1b')
    best_epoch = int(validation['best_epoch'])
    if not 1 <= best_epoch <= 40:
        raise ValueError('Invalid selected epoch')
    csv.field_size_limit(20000000)
    seen = set()
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['id', 'class', 'predicted']:
            raise ValueError('Unexpected CSV header')
        for row in reader:
            stem, _, suffix = row['id'].rpartition('_')
            cls = int(row['class'])
            if not stem or cls not in range(4) or suffix != str(cls) or row['id'] in seen:
                raise ValueError('Invalid or duplicate prediction ID')
            seen.add(row['id'])
    if len(seen) != 3784:
        raise ValueError('Unexpected CSV row count')
    return path, actual, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--authorization', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=60)
    args = parser.parse_args()
    repo = args.repo.resolve()
    auth_path = args.authorization.resolve()
    initial = json.loads(auth_path.read_text(encoding='utf-8'))
    if Path(initial['allowed_run']).name != initial['allowed_run']:
        raise ValueError('Expected a single authorized run basename')
    native = initial.get('execution_location') in {'server', 'local_native'}
    folder = repo / 'outputs' / initial['allowed_run'] if native else repo / 'outputs' / 'remote_runs' / initial['allowed_run']
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / '.kaggle_upload.lock').open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            lock.write(b'1'); lock.flush(); lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('Another uploader already owns this run')
    ledger_path = folder / 'kaggle_upload_status.json'
    ledger = json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.exists() else {}
    hidden = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else {}

    def state(stage, **extra):
        changed = stage != ledger.get('state')
        ledger.update(state=stage, uploader_pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(ledger_path, ledger)
        if changed:
            print(json.dumps(ledger), flush=True)

    def authorization():
        auth = json.loads(auth_path.read_text(encoding='utf-8'))
        if (not auth.get('user_authorized') or auth.get('max_new_submissions') != 1
                or auth.get('competition') != initial['competition']
                or auth.get('allowed_run') != initial['allowed_run']
                or auth.get('execution_location') != initial.get('execution_location')
                or auth.get('config_sha256') != initial.get('config_sha256')
                or auth.get('research_method') != initial.get('research_method')
                or auth.get('submission_prefix') != initial.get('submission_prefix')
                or auth.get('transport_recovery_proof_sha256') != initial.get('transport_recovery_proof_sha256')
                or any(auth.get(key) != initial.get(key) for key in (
                    'recovery_from_remote_server', 'recovery_remote_host', 'recovery_remote_authorization',
                    'cli_executable', 'cli_command', 'credentials_directory'))):
            raise ValueError('Upload authorization was revoked or changed')
        return auth

    def cli(parts, timeout=90):
        auth = authorization()
        environment = dict(os.environ, KAGGLE_CONFIG_DIR=str(repo / auth['credentials_directory']),
                           PYTHONIOENCODING='utf-8')
        command = auth.get('cli_command')
        if command is None:
            prefix = [str(repo / auth['cli_executable'])]
        else:
            if (not isinstance(command, list) or len(command) != 3
                    or command[1:] != ['-m', 'scripts.kaggle_ipv4_cli']
                    or not isinstance(command[0], str)):
                raise ValueError('Only the official Kaggle IPv4 module wrapper is supported')
            prefix = [str(repo / command[0]), *command[1:]]
        result = subprocess.run([*prefix, *parts], cwd=repo,
                                env=environment, capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=timeout, **hidden)
        # Do not retain credentials even if a dependency accidentally prints them.
        secret = json.loads((Path(environment['KAGGLE_CONFIG_DIR']) / 'kaggle.json').read_text())
        result.stdout = sanitize_cli_text(result.stdout, secret.get('key'))
        result.stderr = sanitize_cli_text(result.stderr, secret.get('key'))
        return result

    def history():
        for attempt in range(5):
            try:
                response = cli(['competitions', 'submissions', initial['competition'], '--format', 'json'])
                if response.returncode:
                    raise RuntimeError(response.stderr.strip()[-1500:] or 'Unable to read submission history')
                return json.loads(response.stdout)
            except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError):
                if attempt == 4:
                    raise
                time.sleep(min(30, 5 * 2**attempt))

    try:
        if ledger.get('state') == 'scored':
            return
        manifest_name = 'submission_ready.json' if native else 'download_manifest.json'
        while not (folder / manifest_name).exists():
            authorization()
            sync_path = folder / ('postprocess_status.json' if native else 'sync_status.json')
            if sync_path.exists() and json.loads(sync_path.read_text()).get('state') in {'server_postprocess_failed', 'failed'}:
                state('needs_attention', note='Server submission generation failed; no upload attempted.')
                return
            state('waiting_for_validated_native_artifacts' if native else 'waiting_for_validated_download')
            time.sleep(max(10, args.poll_seconds))
        auth = authorization()
        source, sha, epoch = ready_csv(folder, auth)
        marker = f"CV_PJ|{folder.name}|sha={sha[:16]}"
        method, prefix = submission_identity(auth)
        message = f"{method}; seed42; best epoch {epoch}; {marker}"
        staged = folder / f'{prefix}_epoch{epoch}_seed42_submission.csv'
        if not staged.exists() or digest(staged) != sha:
            shutil.copyfile(source, staged)
        if digest(staged) != sha:
            raise ValueError('Upload staging changed CSV bytes')
        rows = history()
        matches = matches_for_run(rows, folder.name, marker)
        if matches:
            ref = int(matches[0]['ref'])
            state('submitted', submission_ref=ref, recovered_existing_submission=True)
        elif ledger.get('upload_attempts', 0) and not verified_pre_submission_recovery(
                folder, auth, ledger, sha, source.stat().st_size):
            state('manual_review_required', reason='A previous upload may have reached Kaggle; no automatic re-upload.')
            return
        else:
            recovering = bool(ledger.get('upload_attempts', 0))
            state('upload_started', upload_attempts=ledger.get('upload_attempts', 0) + 1,
                  transport_recoveries_used=1 if recovering else 0,
                  recovery_proof_sha256=auth.get('transport_recovery_proof_sha256') if recovering else None,
                  csv_sha256=sha, marker=marker, competition=auth['competition'], upload_file=str(staged))
            # Mark the intent durably before the single non-idempotent request.
            response = cli(['competitions', 'submit', auth['competition'], '-f', str(staged), '-m', message], timeout=1800)
            (folder / 'kaggle_submit_receipt.txt').write_text(
                response.stdout + '\n' + response.stderr, encoding='utf-8')
            match = re.search(r'Submission ref:\s*(\d+)', response.stdout, re.IGNORECASE)
            if match:
                ref = int(match.group(1))
            else:
                rows = history()
                matches = matches_for_run(rows, folder.name, marker)
                if not matches:
                    state('manual_review_required', reason='Upload response did not identify a submission; no automatic re-upload.',
                          cli_exit_code=response.returncode)
                    return
                ref = int(matches[0]['ref'])
            state('submitted', submission_ref=ref)
        auth = authorization()
        auth['upload_performed'] = True
        auth['submission_ref'] = ref
        auth['state'] = 'submitted'
        atomic_json(auth_path, auth)
        for _ in range(60):
            rows = history()
            row = next((row for row in rows if int(row['ref']) == ref), None)
            if row:
                atomic_json(folder / 'kaggle_score.json', row)
                status = str(row.get('status', '')).upper().split('.')[-1]
                if status == 'COMPLETE':
                    state('scored', submission_ref=ref, public_score=row.get('publicScore'), private_score=row.get('privateScore'))
                    return
                if status in {'ERROR', 'FAILED', 'CANCELLED', 'CANCELED'}:
                    state('scoring_failed', submission_ref=ref, kaggle_status=status)
                    return
            time.sleep(max(10, args.poll_seconds))
        state('scoring_pending', submission_ref=ref)
    except Exception as error:
        state('needs_attention', error_type=type(error).__name__,
              note='Stopped without automatic submission retry; inspect local receipt or read-only Kaggle status.')
        raise


if __name__ == '__main__':
    main()

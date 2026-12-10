import csv
import json
import subprocess
import sys

import pytest
import yaml

from scripts.upload_finished_submission import ready_csv
from scripts.upload_finished_submission import main as uploader_main
from scripts.watch_submission import digest


def ready_fixture(tmp_path):
    folder = tmp_path / 'authorized_run'
    folder.mkdir()
    csv_path = folder / 'submission.csv'
    with csv_path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'class', 'predicted'])
        for image in range(946):
            for cls in range(4):
                writer.writerow([f'{image}_{cls}', cls, ' '])
    sha = digest(csv_path)
    validation = dict(images=946, rows=3784, all_rle_round_trips=True, submission_sha256=sha, best_epoch=3)
    (folder / 'submission_validation.json').write_text(json.dumps(validation))
    (folder / 'download_manifest.json').write_text(json.dumps(dict(
        run_dir='/remote/outputs/authorized_run', validation=validation,
        artifacts=[dict(path='/remote/outputs/authorized_run/submission.csv', sha256=sha)])))
    (folder / 'sync_status.json').write_text(json.dumps(dict(state='completed', all_sha256_verified=True)))
    (folder / 'config.yaml').write_text(yaml.safe_dump(dict(
        model=dict(name='unet', encoder='resnet34'), training=dict(epochs=40),
        experiment=dict(seed=42), modules=dict(weighted_ce=True, scale_aware_sampling=False))))
    auth = dict(allowed_run=folder.name, user_authorized=True, max_new_submissions=1)
    return folder, auth, sha


def test_only_verified_authorized_artifact_is_selected(tmp_path):
    folder, auth, sha = ready_fixture(tmp_path)
    path, actual_sha, epoch = ready_csv(folder, auth)
    assert path.name == 'submission.csv' and actual_sha == sha and epoch == 3


@pytest.mark.parametrize('problem', ['revoked', 'wrong_run', 'changed_csv', 'incomplete_download'])
def test_unsafe_upload_candidate_is_rejected_before_network(tmp_path, problem):
    folder, auth, _ = ready_fixture(tmp_path)
    if problem == 'revoked':
        auth['user_authorized'] = False
    elif problem == 'wrong_run':
        auth['allowed_run'] = 'another_run'
    elif problem == 'changed_csv':
        with (folder / 'submission.csv').open('a') as stream:
            stream.write('tampered\n')
    else:
        (folder / 'sync_status.json').write_text(json.dumps(dict(state='downloading')))
    with pytest.raises(ValueError):
        ready_csv(folder, auth)


def uploader_fixture(tmp_path):
    folder, auth, _ = ready_fixture(tmp_path)
    destination = tmp_path / 'outputs' / 'remote_runs' / folder.name
    destination.parent.mkdir(parents=True)
    folder.rename(destination)
    credentials = tmp_path / 'credentials'
    credentials.mkdir()
    (credentials / 'kaggle.json').write_text(json.dumps(dict(username='test', key='not-a-real-secret')))
    auth.update(competition='test-competition', credentials_directory='credentials', cli_executable='fake-kaggle.exe')
    path = tmp_path / 'authorization.json'
    path.write_text(json.dumps(auth))
    return destination, path


def test_scored_upload_is_not_submitted_again(tmp_path, monkeypatch):
    folder, authorization = uploader_fixture(tmp_path)
    calls = []
    submitted = {}

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[2] == 'submit':
            submitted['message'] = command[command.index('-m') + 1]
            return subprocess.CompletedProcess(command, 0, 'Submission ref: 42', '')
        rows = [] if not submitted else [dict(ref=42, description=submitted['message'], status='SubmissionStatus.COMPLETE', publicScore='0.5', privateScore='0.6')]
        return subprocess.CompletedProcess(command, 0, json.dumps(rows), '')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    monkeypatch.setattr(sys, 'argv', ['uploader', '--repo', str(tmp_path), '--authorization', str(authorization)])
    uploader_main()
    uploader_main()
    assert sum(command[2] == 'submit' for command in calls) == 1
    ledger = json.loads((folder / 'kaggle_upload_status.json').read_text())
    assert ledger['state'] == 'scored' and ledger['submission_ref'] == 42


def test_uncertain_previous_attempt_requires_review_not_reupload(tmp_path, monkeypatch):
    folder, authorization = uploader_fixture(tmp_path)
    (folder / 'kaggle_upload_status.json').write_text(json.dumps(dict(state='needs_attention', upload_attempts=1)))
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, '[]', '')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    monkeypatch.setattr(sys, 'argv', ['uploader', '--repo', str(tmp_path), '--authorization', str(authorization)])
    uploader_main()
    assert not any(command[2] == 'submit' for command in calls)
    assert json.loads((folder / 'kaggle_upload_status.json').read_text())['state'] == 'manual_review_required'


def server_fixture(tmp_path):
    folder, auth, sha = ready_fixture(tmp_path)
    files = [folder / name for name in ('submission.csv', 'submission_validation.json', 'config.yaml')]
    validation = json.loads(files[1].read_text())
    manifest = dict(run_dir=folder.as_posix(), validation=validation,
                    artifacts=[dict(path=p.as_posix(), sha256=digest(p), bytes=p.stat().st_size) for p in files])
    (folder / 'submission_ready.json').write_text(json.dumps(manifest))
    auth.update(execution_location='server', config_sha256=digest(folder / 'config.yaml'))
    return folder, auth, sha


def test_server_ready_does_not_require_laptop_download(tmp_path):
    folder, auth, sha = server_fixture(tmp_path)
    (folder / 'download_manifest.json').unlink()
    (folder / 'sync_status.json').unlink()
    assert ready_csv(folder, auth)[1] == sha


@pytest.mark.parametrize('problem', ['changed_config', 'changed_artifact', 'escaping_path'])
def test_server_ready_checks_authorized_config_and_all_artifacts(tmp_path, problem):
    folder, auth, _ = server_fixture(tmp_path)
    if problem == 'changed_config':
        auth['config_sha256'] = '0' * 64
    elif problem == 'changed_artifact':
        (folder / 'config.yaml').write_text('modified')
    else:
        path = folder / 'submission_ready.json'
        manifest = json.loads(path.read_text())
        manifest['artifacts'][0]['path'] = str(tmp_path / 'outside.csv')
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        ready_csv(folder, auth)

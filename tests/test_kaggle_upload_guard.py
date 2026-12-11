import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.upload_finished_submission import (
    ready_csv, submission_identity, validate_research_config, verified_pre_submission_recovery,
)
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


def test_local_native_uses_local_paths_and_verifies_all_artifacts(tmp_path):
    folder, auth, sha = server_fixture(tmp_path)
    auth['execution_location'] = 'local_native'
    path = folder/'submission_ready.json'
    manifest = json.loads(path.read_text())
    manifest['run_dir'] = str(folder)
    for item in manifest['artifacts']:
        item['path'] = str(folder/Path(item['path']).name)
    path.write_text(json.dumps(manifest))
    (folder/'sync_status.json').unlink()
    (folder/'download_manifest.json').unlink()
    assert ready_csv(folder, auth)[1] == sha
    with (folder/'submission.csv').open('a') as f:
        f.write('tampered\n')
    with pytest.raises(ValueError, match='digest mismatch'):
        ready_csv(folder, auth)


def test_scored_local_native_never_reuploads(tmp_path, monkeypatch):
    folder = tmp_path/'outputs'/'native_run';folder.mkdir(parents=True)
    (folder/'kaggle_upload_status.json').write_text(json.dumps({'state':'scored','submission_ref':42}))
    authorization = tmp_path/'native_auth.json'
    authorization.write_text(json.dumps({'allowed_run':'native_run','execution_location':'local_native',
        'user_authorized':False,'max_new_submissions':1,'competition':'test'}))
    def no_network(*args, **kwargs):
        raise AssertionError('A scored native run must not invoke network or wait')
    monkeypatch.setattr(subprocess,'run',no_network)
    monkeypatch.setattr('scripts.upload_finished_submission.time.sleep',no_network)
    monkeypatch.setattr(sys,'argv',['uploader','--repo',str(tmp_path),'--authorization',str(authorization)])
    uploader_main()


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


def research_config():
    return dict(modules={key: False for key in (
        'weighted_ce', 'class_aware_sampling', 'scale_aware_sampling', 'csas',
        'color_jitter', 'mixstyle', 'fourier_style_mix', 'adaptive_style',
        'boundary_head', 'boundary_guided_skip')},
        training=dict(batch_size=8, workers=4, amp=True, warmup_epochs=3,
                      learning_rate=.0003, weight_decay=.0001),
        data=dict(size=512, crop_min_scale=.5))


def test_only_scale_change_can_be_authorized_without_weighted_ce():
    validate_research_config(research_config())
    assert submission_identity(dict(research_method='C scale range', submission_prefix='C_scale')) == ('C scale range', 'C_scale')


def test_server_exact_config_authorization_accepts_a_new_c_method(tmp_path):
    folder, auth, sha = server_fixture(tmp_path)
    config = research_config()
    config.update(model=dict(name='unet', encoder='resnet34'), experiment=dict(seed=42))
    config['training']['epochs'] = 40
    path = folder / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    manifest_path = folder / 'submission_ready.json'
    manifest = json.loads(manifest_path.read_text())
    for item in manifest['artifacts']:
        if item['path'].endswith('/config.yaml'):
            item.update(sha256=digest(path), bytes=path.stat().st_size)
    manifest_path.write_text(json.dumps(manifest))
    auth.update(config_sha256=digest(path), research_method='C scale range', submission_prefix='C_scale')
    assert ready_csv(folder, auth)[1] == sha


def test_downloaded_research_method_requires_exact_config_hash(tmp_path):
    folder, auth, sha = ready_fixture(tmp_path)
    config = research_config()
    config.update(model=dict(name='unet', encoder='resnet34'), experiment=dict(seed=42))
    config['training']['epochs'] = 40
    path = folder / 'config.yaml';path.write_text(yaml.safe_dump(config))
    auth.update(research_method='C scale range', submission_prefix='C_scale', config_sha256=digest(path))
    assert ready_csv(folder, auth)[1] == sha
    with path.open('a') as stream:
        stream.write('\n# unapproved byte change\n')
    with pytest.raises(ValueError):
        ready_csv(folder, auth)


@pytest.mark.parametrize('problem', ['A_module', 'B_module', 'baseline', 'batch_change', 'invalid_scale'])
def test_research_phase_rejects_out_of_scope_configuration(problem):
    config = research_config()
    if problem == 'A_module':
        config['modules']['mixstyle'] = True
    elif problem == 'B_module':
        config['modules']['boundary_head'] = True
    elif problem == 'baseline':
        config['data']['crop_min_scale'] = .8
    elif problem == 'batch_change':
        config['training']['batch_size'] = 16
    else:
        config['data']['crop_min_scale'] = float('nan')
    with pytest.raises(ValueError):
        validate_research_config(config)


def test_submission_prefix_cannot_escape_run_folder():
    with pytest.raises(ValueError):
        submission_identity(dict(submission_prefix='../outside'))


def recovery_fixture(tmp_path):
    folder, auth, sha = server_fixture(tmp_path)
    size = (folder / 'submission.csv').stat().st_size
    ledger = dict(upload_attempts=1, csv_sha256=sha, state='manual_review_required')
    proof = dict(run=folder.name, csv_sha256=sha, csv_bytes=size,
                 observed_csv_positions=[0], process_rchar=0, official_kaggle_version='2.2.5',
                 original_cli_stopped_before_csv_read=True, original_uploader_exited=True,
                 kaggle_history_verified_empty_after_stop=True, ipv4_transport_preflight_passed=True,
                 original_cli_pid=999999998, original_uploader_pid=999999999, original_ledger=ledger)
    path = folder / 'pre_submission_transport_proof.json'
    path.write_text(json.dumps(proof))
    auth.update(transport_recovery_proof=path.name, transport_recovery_proof_sha256=digest(path))
    return folder, auth, ledger, sha, size, proof


def test_proven_zero_byte_pre_submission_abort_has_one_recovery(tmp_path):
    folder, auth, ledger, sha, size, _ = recovery_fixture(tmp_path)
    assert verified_pre_submission_recovery(folder, auth, ledger, sha, size)
    ledger['upload_attempts'] = 2
    assert not verified_pre_submission_recovery(folder, auth, ledger, sha, size)


@pytest.mark.parametrize('problem', ['no_history_proof', 'file_already_read', 'hash_tampered', 'unknown_pid_state'])
def test_ambiguous_or_unverified_upload_never_gets_transport_recovery(tmp_path, problem):
    folder, auth, ledger, sha, size, proof = recovery_fixture(tmp_path)
    path = folder / auth['transport_recovery_proof']
    if problem == 'no_history_proof':
        proof['kaggle_history_verified_empty_after_stop'] = False
    elif problem == 'file_already_read':
        proof['observed_csv_positions'] = [100]
    elif problem == 'unknown_pid_state':
        proof['original_uploader_exited'] = False
    else:
        auth['transport_recovery_proof_sha256'] = '0' * 64
    path.write_text(json.dumps(proof))
    if problem != 'hash_tampered':
        auth['transport_recovery_proof_sha256'] = digest(path)
    assert not verified_pre_submission_recovery(folder, auth, ledger, sha, size)


@pytest.mark.parametrize('remote_state,expected', [
    (dict(revoked=True, original_processes_absent=True), True),
    (dict(revoked=False, original_processes_absent=True), False),
    (dict(revoked=True, original_processes_absent=False), False),
])
def test_cross_host_recovery_checks_live_remote_revocation(tmp_path, monkeypatch, remote_state, expected):
    folder, auth, ledger, sha, size, proof = recovery_fixture(tmp_path)
    auth.update(execution_location='download', recovery_from_remote_server=True,
                recovery_remote_host='unit-test-host', recovery_remote_authorization='/repo/logs/auth.json')
    proof['original_upload_queue_revoked'] = True
    path = folder / auth['transport_recovery_proof'];path.write_text(json.dumps(proof))
    auth['transport_recovery_proof_sha256'] = digest(path)

    def read_only_ssh(command, **kwargs):
        assert command[0] == 'ssh' and command[-2:] == ['python3', '-']
        assert 'revoked=' in kwargs['input']
        return subprocess.CompletedProcess(command, 0, json.dumps(remote_state), '')

    monkeypatch.setattr(subprocess, 'run', read_only_ssh)
    assert verified_pre_submission_recovery(folder, auth, ledger, sha, size) is expected

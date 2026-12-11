import subprocess

from experiments.provenance import git_state, training_git_record


def test_workspace_commit_drift_does_not_relabel_training_start(tmp_path):
    def git(*args):
        return subprocess.run(['git','-c','user.name=provenance-test','-c','user.email=test@example.invalid',
                               '-c','commit.gpgsign=false',*args],cwd=tmp_path,capture_output=True,text=True,
                              encoding='utf-8',errors='replace',check=True).stdout.strip()
    git('init')
    git('commit','--allow-empty','-m','simulated training start')
    start=git_state(tmp_path)
    git('commit','--allow-empty','-m','workspace advanced while process still used loaded code')
    end=git_state(tmp_path)
    report=training_git_record(start,start,end)
    assert start['git_commit'] != end['git_commit']
    assert report['git_commit']==start['git_commit'] and report['completion_git_commit']==end['git_commit']
    assert report['workspace_head_changed_during_process'] is True


def test_resume_keeps_initial_and_current_process_source_separate():
    report=training_git_record(dict(git_commit='resume',git_dirty=False),
                               dict(git_commit='initial',git_dirty=False),dict(git_commit='resume',git_dirty=False))
    assert report['git_commit']=='resume' and report['initial_git_commit']=='initial'
    assert report['workspace_head_changed_during_process'] is False


def test_missing_start_metadata_is_not_invented_from_completion_head():
    report=training_git_record({}, {}, dict(git_commit='later',git_dirty=False))
    assert report['git_commit'] is None and report['initial_git_commit'] is None
    assert report['completion_git_commit']=='later' and report['workspace_head_changed_during_process'] is None

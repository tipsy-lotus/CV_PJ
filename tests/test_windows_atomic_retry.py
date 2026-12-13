import json
import os
from pathlib import Path
import pytest
from scripts import watch_submission as watcher


def sharing_error():
    error=PermissionError(13,'simulated sharing violation')
    error.winerror=5
    return error


def test_transient_reader_keeps_old_value_then_atomically_replaces(tmp_path,monkeypatch):
    path=tmp_path/'state.json';path.write_text('{"old": true}')
    original=Path.replace;calls=[];sleeps=[]
    def replace(source,destination):
        calls.append(source)
        assert json.loads(path.read_text())=={'old':True}
        assert source.name==f'state.json.{os.getpid()}.tmp'
        if len(calls)<3:raise sharing_error()
        return original(source,destination)
    monkeypatch.setattr(Path,'replace',replace)
    monkeypatch.setattr(watcher.time,'sleep',sleeps.append)
    watcher.atomic_json(path,{'new':True})
    assert json.loads(path.read_text())=={'new':True}
    assert len(calls)==3 and len(sleeps)==2


def test_persistent_denial_is_bounded_and_cannot_replace_old_ledger(tmp_path,monkeypatch):
    path=tmp_path/'state.json';path.write_text('{"upload_attempts": 0}')
    calls=[];sleeps=[]
    def replace(*args):calls.append(1);raise sharing_error()
    monkeypatch.setattr(Path,'replace',replace)
    monkeypatch.setattr(watcher.time,'sleep',sleeps.append)
    with pytest.raises(PermissionError):watcher.atomic_json(path,{'upload_attempts':1})
    assert len(calls)==31 and len(sleeps)==30 and sum(sleeps)<6
    assert json.loads(path.read_text())=={'upload_attempts':0}


def test_unrelated_permission_error_is_not_hidden(tmp_path,monkeypatch):
    calls=[]
    def replace(*args):calls.append(1);raise PermissionError('ordinary access failure')
    monkeypatch.setattr(Path,'replace',replace)
    monkeypatch.setattr(watcher.time,'sleep',lambda _:pytest.fail('Must not retry other errors'))
    with pytest.raises(PermissionError):watcher.atomic_json(tmp_path/'state.json',{})
    assert len(calls)==1

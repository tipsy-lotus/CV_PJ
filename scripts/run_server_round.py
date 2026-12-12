"""Execute one pre-registered server round inside tmux; max two trainers."""
import argparse
from datetime import datetime,timedelta,timezone
import hashlib,json,os
from pathlib import Path
import subprocess,sys


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(v,indent=2),encoding='utf-8');t.replace(p)
def utc():return datetime.now(timezone.utc)


def validate_round(phase,run,head,config_sha):
    if phase.get('paused') or phase.get('max_rounds')!=4 or phase.get('max_parallel')!=2:
        raise ValueError('Expected active four-round, two-concurrent server phase')
    rows=phase['rounds']
    if len(rows)!=4 or {r['method'] for r in rows}!={'C1','C2','C4','C10'}:
        raise ValueError('Expected exactly C1 C2 C4 C10')
    matches=[r for r in rows if r['run']==run]
    if len(matches)!=1:raise ValueError('Unknown or duplicate run')
    row=matches[0]
    if row['state']!='planned' or row['epochs']!=40 or row['submission_limit']!=1:
        raise ValueError('Run already started or budget changed')
    if row['source_commit']!=head or row['input_config_sha256']!=config_sha:
        raise ValueError('Source/config identity mismatch')
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--budget',type=Path,required=True);p.add_argument('--run',required=True);a=p.parse_args()
    if sys.platform!='linux' or not os.environ.get('TMUX'):raise RuntimeError('Linux tmux session required')
    import fcntl
    repo=Path(__file__).resolve().parents[1];os.chdir(repo)
    from scripts.watch_submission import training_processes
    budget_path=a.budget.resolve();lock_path=budget_path.with_suffix('.lock')
    def update(**fields):
        with lock_path.open('a') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            budget=json.loads(budget_path.read_text());row=next(r for r in budget['server_four_round_phase']['rounds'] if r['run']==a.run)
            row.update(fields);write(budget_path,budget)
    with lock_path.open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        budget=json.loads(budget_path.read_text());phase=budget['server_four_round_phase']
        if budget.get('stop_requested'):raise RuntimeError('Global pause requested')
        head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        if subprocess.check_output(['git','status','--porcelain'],text=True).strip():raise RuntimeError('Commit source first')
        if subprocess.check_output(['git','branch','--show-current'],text=True).strip()!='feature/class-scale':raise RuntimeError('C branch required')
        candidate=next(r for r in phase['rounds'] if r['run']==a.run)
        config=repo/candidate['config'];row=validate_round(phase,a.run,head,digest(config))
        if digest(repo.parent/'data/syntheworld/pairs.csv')!=row['manifest_sha256']:raise ValueError('Data changed')
        occupied=[r for r in phase['rounds'] if r['state'] in ('starting','running')]
        for other in occupied:
            if not (Path('/proc')/str(other['wrapper_pid'])).exists():raise RuntimeError('Stale reservation: inspect before recovery')
        if len(occupied)>=2 or len(training_processes())>=2:raise RuntimeError('Two-trainer capacity reached')
        output=repo/'outputs'/a.run
        if output.exists():raise FileExistsError('Refuse output overwrite or implicit restart')
        row.update(state='starting',wrapper_pid=os.getpid(),started_utc=utc().isoformat(),tmux_session=subprocess.check_output(['tmux','display-message','-p','#{session_name}'],text=True).strip())
        write(budget_path,budget)
    control=repo/'logs/automation'/a.run;control.mkdir(exist_ok=False)
    cmd=[sys.executable,'-u','-m','experiments.train','--config',str(config.relative_to(repo)),'--data-root','../data/syntheworld','--device','cuda','--output',str(output)]
    try:
        with (control/'training.stdout.log').open('xb') as log:
            env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONIOENCODING='utf-8')
            child=subprocess.Popen(cmd,cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            started=utc();update(state='running',training_pid=child.pid,command=cmd,first_check_utc=(started+timedelta(hours=6)).isoformat())
            code=child.wait()
        final=output/'final_results.json'
        state='training_finished_pending_verification' if code==0 and final.is_file() else ('paused_at_checkpoint' if code==0 and (output/'STOP_AFTER_EPOCH').exists() else 'needs_attention')
        update(state=state,exit_code=code,exited_utc=utc().isoformat())
        if code:raise SystemExit(code)
    except Exception as error:
        update(state='needs_attention',error_type=type(error).__name__);raise


if __name__=='__main__':main()

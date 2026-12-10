"""Event-driven server research dispatch; never starts an agent before a scored round."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

from scripts.watch_submission import atomic_json, training_processes


def decision(repo, budget):
    """Read actual run outcomes; a ledger's claimed state is not score evidence."""
    rounds = budget['rounds']
    limit = budget['max_formal_rounds']
    if not 1 <= limit <= 4 or not 1 <= len(rounds) <= limit:
        raise ValueError('Invalid authorized round budget')
    names = [row['run'] for row in rounds]
    if len(names) != len(set(names)) or any(Path(name).name != name for name in names):
        raise ValueError('Duplicate or unsafe run identity')
    if budget.get('stop_requested'):
        return dict(action='stop', reason='user_stop_requested')
    best = float(budget['baseline_private_score'])
    streak = 0
    observed = []
    for item in rounds:
        run = repo / 'outputs' / item['run']
        if (run / 'STOP_AFTER_EPOCH').exists():
            return dict(action='stop', reason='run_pause_requested')
        status_file = run / 'kaggle_upload_status.json'
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        if status.get('state') in {'manual_review_required', 'needs_attention', 'scoring_failed'}:
            return dict(action='attention', reason='submission_requires_review', run=item['run'])
        if status.get('state') != 'scored':
            return dict(action='wait', reason='awaiting_verified_score', run=item['run'])
        final_path, score_path = run / 'final_results.json', run / 'kaggle_score.json'
        if not final_path.exists() or not score_path.exists():
            raise ValueError('Scored run is missing final results or score evidence')
        score = json.loads(score_path.read_text())
        if str(score.get('status', '')).upper().split('.')[-1] != 'COMPLETE':
            raise ValueError('Score record is not complete')
        if int(score['ref']) != int(status['submission_ref']):
            raise ValueError('Score reference disagrees with upload receipt')
        value = score.get('privateScore')
        if value in (None, ''):
            return dict(action='attention', reason='private_score_unavailable', run=item['run'])
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid private score')
        improved = value > best
        streak = 0 if improved else streak + 1
        best = max(best, value)
        observed.append(dict(run=item['run'], submission_ref=score['ref'],
                             private_score=value, public_score=score.get('publicScore'),
                             improved_previous_best=improved))
    outcome = dict(best_private_score=best, consecutive_no_improvement=streak, outcomes=observed)
    if best >= budget['target_private_score']:
        return dict(action='stop', reason='score_target_observed_report_required', **outcome)
    if streak >= budget['max_consecutive_no_improvement']:
        return dict(action='stop', reason='no_improvement_limit', **outcome)
    if len(rounds) >= limit:
        return dict(action='stop', reason='round_budget_exhausted', **outcome)
    return dict(action='dispatch', reason='one_new_round_permitted', **outcome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--budget', type=Path, required=True)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--agent', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=60)
    parser.add_argument('--inspect-only', action='store_true')
    args = parser.parse_args()
    repo = args.repo.resolve()
    state_path = args.budget.parent / 'research_controller_status.json'
    if args.inspect_only:
        print(json.dumps(decision(repo, json.loads(args.budget.read_text())), indent=2))
        return
    import fcntl
    lock = (args.budget.parent / '.research_controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads(state_path.read_text()) if state_path.exists() else {'dispatches': []}

    def save(stage, **extra):
        changed = stage != state.get('state')
        state.update(state=stage, controller_pid=os.getpid(),
                     updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(state_path, state)
        if changed:
            print(json.dumps({'state': stage, **extra}), flush=True)

    try:
        while True:
            budget = json.loads(args.budget.read_text())
            result = decision(repo, budget)
            if result['action'] in {'stop', 'attention'}:
                save(result['action'], decision=result)
                return
            if result['action'] == 'wait' or training_processes():
                save('waiting_for_current_round', decision=result)
                time.sleep(max(10, args.poll_seconds))
                continue
            # A prior invocation may have created work even if it died without
            # updating the budget. Never blindly replay a code/training action.
            count = len(budget['rounds'])
            previous = next((x for x in state['dispatches'] if x['after_round_count'] == count), None)
            if previous:
                save('attention', reason='prior_dispatch_needs_reconciliation')
                return
            login = subprocess.run([str(args.agent), 'login', 'status'],
                                   capture_output=True, text=True, timeout=20)
            if login.returncode:
                save('waiting_for_personal_agent_login')
                time.sleep(max(10, args.poll_seconds))
                continue
            if subprocess.check_output(['git', 'branch', '--show-current'], cwd=repo, text=True).strip() != 'feature/class-scale':
                raise ValueError('Research is restricted to feature/class-scale')
            if subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True).strip():
                raise ValueError('Preserve existing changes before agent dispatch')
            stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            output = args.budget.parent / f'research_agent_{stamp}'
            output.mkdir(exist_ok=False)
            prompt = args.handoff.read_text(encoding='utf-8-sig') + (
                '\n\nCONTROLLER TRANSFER: ownership is now transferred to this invocation. '
                f'Exactly {count} formal round(s) are registered; start at most ONE new round. '
                'Read current result files and budget before making any decision. '
                'Analyze the current round and write a reproducible one-factor plan. '
                'Test implementation, commit before formal training, and durably register '
                'the unique next run in the shared budget before starting its training. '
                'Arrange validated prediction and one authorized upload on the server. '
                'Return after those detached processes are verified alive; the controller '
                'will wait for that run to be scored. If no justified experiment exists, '
                'write the stage report and return without launching anything. '
                'Never change max_formal_rounds, target, stop limits or baseline scores. '
                'Do not enable paid services, print secrets, edit main or rerun baseline. '
                'Do not launch a second AI controller or delegate to additional agents. '
                'Use workspace-write and automatic review; do not bypass sandbox restrictions.\n'
            )
            (output / 'prompt.txt').write_text(prompt, encoding='utf-8')
            state['dispatches'].append(dict(after_round_count=count, output=str(output), state='started'))
            save('agent_running', decision=result)
            # CLI defaults choose the model. No danger-full-access or approval bypass.
            with (output / 'events.jsonl').open('w') as events, (output / 'stderr.log').open('w') as errors:
                response = subprocess.run([str(args.agent), 'exec', '--sandbox', 'workspace-write',
                                           '--approve-for-me', '--cd', str(repo), '--json',
                                           '--output-last-message', str(output / 'last_message.txt'), '-'],
                                          input=prompt, text=True, stdout=events, stderr=errors, cwd=repo)
            updated = json.loads(args.budget.read_text())
            state['dispatches'][-1].update(state='returned', exit_code=response.returncode)
            # Immutable phase authorization remains binding on all future calls.
            fixed = ('max_formal_rounds', 'target_private_score', 'baseline_private_score',
                     'baseline_public_score', 'max_epochs_per_round', 'max_consecutive_no_improvement')
            if any(updated[key] != budget[key] for key in fixed):
                raise ValueError('Phase authorization changed during agent dispatch')
            if updated['rounds'][:count] != budget['rounds']:
                raise ValueError('Existing round registrations were modified')
            if response.returncode or len(updated['rounds']) != count + 1:
                save('attention', reason='agent_return_requires_review')
                return
            save('waiting_for_new_round')
    except Exception as error:
        save('attention', error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    main()

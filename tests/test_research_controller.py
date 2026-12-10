import json

import pytest

from scripts.research_controller import decision


def fixture(tmp_path, scores):
    budget = dict(max_formal_rounds=4, baseline_private_score=.57960,
                  target_private_score=.65, max_consecutive_no_improvement=3,
                  rounds=[])
    for index, score in enumerate(scores):
        name = f'round_{index + 1}'
        budget['rounds'].append(dict(run=name))
        run = tmp_path / 'outputs' / name
        run.mkdir(parents=True)
        if score is not None:
            for filename, value in {
                'final_results.json': dict(best_epoch=40),
                'kaggle_upload_status.json': dict(state='scored', submission_ref=index + 1),
                'kaggle_score.json': dict(ref=index + 1, status='SubmissionStatus.COMPLETE',
                                          privateScore=str(score), publicScore='0.5'),
            }.items():
                (run / filename).write_text(json.dumps(value))
    return budget


@pytest.mark.parametrize('scores,action,reason', [
    ([None], 'wait', 'awaiting_verified_score'),
    ([.60], 'dispatch', 'one_new_round_permitted'),
    ([.65], 'stop', 'score_target_observed_report_required'),
    ([.50, .51, .52], 'stop', 'no_improvement_limit'),
    ([.60, .59, .61, .62], 'stop', 'round_budget_exhausted'),
    ([.60, .59, .61], 'dispatch', 'one_new_round_permitted'),
])
def test_dispatch_requires_actual_results_and_remaining_budget(tmp_path, scores, action, reason):
    result = decision(tmp_path, fixture(tmp_path, scores))
    assert result['action'] == action and result['reason'] == reason


def test_claimed_budget_state_does_not_replace_actual_score(tmp_path):
    budget = fixture(tmp_path, [None])
    budget['rounds'][0].update(state='scored', private_score=.99)
    assert decision(tmp_path, budget)['action'] == 'wait'


@pytest.mark.parametrize('kind', ['global_stop', 'epoch_stop', 'ambiguous_upload'])
def test_stop_and_review_prevent_any_new_dispatch(tmp_path, kind):
    budget = fixture(tmp_path, [.60])
    run = tmp_path / 'outputs' / 'round_1'
    if kind == 'global_stop':
        budget['stop_requested'] = True
    elif kind == 'epoch_stop':
        (run / 'STOP_AFTER_EPOCH').touch()
    else:
        (run / 'kaggle_upload_status.json').write_text(json.dumps(dict(state='manual_review_required')))
    assert decision(tmp_path, budget)['action'] in {'stop', 'attention'}


def test_mismatched_score_reference_cannot_dispatch(tmp_path):
    budget = fixture(tmp_path, [.60])
    p = tmp_path / 'outputs/round_1/kaggle_score.json'
    value = json.loads(p.read_text()); value['ref'] = 99; p.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        decision(tmp_path, budget)


def test_duplicate_run_cannot_bypass_round_budget(tmp_path):
    budget = fixture(tmp_path, [.60])
    budget['rounds'].append(dict(run='round_1'))
    with pytest.raises(ValueError):
        decision(tmp_path, budget)

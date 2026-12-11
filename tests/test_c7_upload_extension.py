import copy
from pathlib import Path

import pytest
import yaml

from scripts.upload_finished_submission import validate_research_config


def c7():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / 'configs/defaults.yaml').read_text(encoding='utf-8'))
    for name, values in yaml.safe_load((root / 'configs/class_scale/C7_context_scale_local.yaml').read_text(encoding='utf-8')).items():
        config.setdefault(name, {}).update(values)
    return config


def test_accepts_actual_independent_C7():
    validate_research_config(c7())


@pytest.mark.parametrize('change', ['disabled', 'zero_probability', 'identity', 'nan', 'A_module', 'weighted_stack'])
def test_rejects_noop_or_unauthorized_changes(change):
    config = copy.deepcopy(c7())
    if change == 'disabled':
        config['context_scale']['enabled'] = False
    elif change == 'zero_probability':
        config['context_scale']['probability'] = 0
    elif change == 'identity':
        config['context_scale'].update(min_scale=1, max_scale=1)
    elif change == 'nan':
        config['context_scale']['min_scale'] = float('nan')
    elif change == 'A_module':
        config['modules']['color_jitter'] = True
    else:
        config['modules']['weighted_ce'] = True
    with pytest.raises(ValueError):
        validate_research_config(config)


@pytest.mark.parametrize('descriptions,raises', [
    ([], False),
    (['CV_PJ|C7_run|sha=abcd'], False),
    (['CV_PJ|C7_run|sha=DIFFERENT'], True),
    (['CV_PJ|C7_run|sha=abcd', 'CV_PJ|C7_run|sha=abcd'], True),
    (['CV_PJ|C7_run|sha=abcd', 'CV_PJ|C7_run|sha=DIFFERENT'], True),
    (['CV_PJ|C7_other|sha=abcd'], False),
])
def test_experiment_level_upload_dedup(descriptions, raises):
    from scripts.upload_finished_submission import matches_for_run
    rows = [{'description': d} for d in descriptions]
    if raises:
        with pytest.raises(ValueError):
            matches_for_run(rows, 'C7_run', 'CV_PJ|C7_run|sha=abcd')
    else:
        result = matches_for_run(rows, 'C7_run', 'CV_PJ|C7_run|sha=abcd')
        assert len(result) == (1 if 'CV_PJ|C7_run|sha=abcd' in descriptions else 0)

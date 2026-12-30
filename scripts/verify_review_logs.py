"""Independently verify all-LLM provenance, frozen prompt, coverage and ZIP contents."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import zipfile
from sklearn.metrics import f1_score
from api_client import ROOT, MODEL, DEFAULT_KEY, atomic_json, parse_label, read_key, sha
from task2_apo_xhigh import fingerprint, PROMPT, usage_of
from api_xhigh import EFFORT


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def verify(run):
    plan = json.loads((run / 'plan.json').read_text())
    frozen = json.loads((run / 'frozen.json').read_text())
    optimization = json.loads((run / 'optimization-result.json').read_text())
    config = json.loads((run / 'all-test/run.json').read_text())
    result = json.loads((run / 'all-test/result.json').read_text())
    assert all(obj['reasoning_effort'] == EFFORT for obj in [plan, frozen, optimization, config, result])
    prompt = (run / 'frozen-prompt.txt').read_text()
    assert prompt == frozen['prompt'] == config['prompt']
    assert fingerprint(prompt) == frozen['prompt_sha256'] == config['prompt_sha256'] == optimization['prompt_sha256']
    assert optimization['prompt_changed_after_holdout'] is False
    history = json.loads((run / 'search-history.json').read_text())
    best_score = max(row['selection_macro_f1'] for row in history)
    winner = next(row for row in history if row['selection_macro_f1'] == best_score)
    assert frozen['name'] == winner['name']
    assert frozen['selection_macro_f1'] == best_score
    disclosure = json.loads((ROOT / 'evidence/provider-disclosure.json').read_text())
    assert sha(ROOT / 'organizer-audit.zip') == disclosure['source_archive_sha256']
    with zipfile.ZipFile(ROOT / 'organizer-audit.zip') as archive:
        original_record = json.loads(archive.read('review-metadata.json'))
        original_frozen_bytes = archive.read(disclosure['original_frozen_config'])
        original_frozen = json.loads(original_frozen_bytes)
    assert fingerprint(original_frozen_bytes.decode()) == json.loads((ROOT / 'evidence/original-frozen-record.json').read_text())['original_sha256']
    for key in ('api_provider', 'api_base_url', 'model_identifier', 'reasoning_effort', 'prompt_sha256'):
        assert disclosure[key] == original_record[key]
    for key in ('model', 'prompt', 'prompt_sha256', 'reasoning_effort', 'training_sha256', 'frozen_at_utc'):
        assert original_frozen[key] == frozen[key]
    assert disclosure['api_base_url'] == original_frozen['base_url']
    assert frozen['prompt_sha256'] == winner['prompt_sha256']
    if optimization['baseline_holdout_reuses_identical_prompt']:
        assert frozen['prompt'] == PROMPT
        assert optimization['heldout_macro_f1'] == optimization['baseline_prompt_heldout_macro_f1']
    assert sha(ROOT / 'data/task2/train.json') == plan['training_sha256'] == frozen['training_sha256']
    test = ROOT / 'data/task2/test.json'
    assert sha(test) == config['test_sha256']
    inputs = json.loads(test.read_text())
    expected = {row['id']: row['text'] for row in inputs}
    assert len(expected) == len(inputs) == 7031
    groups = {name: set() for name in plan['splits']}
    memberships = {i: name for name, indices in plan['splits'].items() for i in indices}
    assert len(memberships) == sum(len(indices) for indices in plan['splits'].values())
    with (ROOT / 'data/gpu/task2/records.jsonl').open() as stream:
        for i, line in enumerate(stream):
            if i in memberships:
                groups[memberships[i]].add(json.loads(line)['group'])
    names = list(groups)
    assert all(groups[a].isdisjoint(groups[b]) for i, a in enumerate(names) for b in names[i + 1:])
    assert sha(ROOT / 'data/gpu/task2/records.jsonl') == plan['records_sha256']
    frozen_at = datetime.fromisoformat(frozen['frozen_at_utc'])
    training = list(jsonl(ROOT / 'data/gpu/task2/records.jsonl'))
    manifest = json.loads((ROOT / 'data/gpu/task2/manifest.json').read_text())
    for name, partition in [('feedback', 'inner_train'), ('selection', 'inner_dev'), ('holdout', 'outer_test')]:
        assert set(plan['splits'][name]).issubset(set(manifest['splits'][partition]))
    checked_evaluations = 0
    for folder in sorted((run / 'evaluations').iterdir()):
        evaluation = json.loads((folder / 'run.json').read_text())
        report = json.loads((folder / 'result.json').read_text())
        assert evaluation['reasoning_effort'] == EFFORT
        split = 'holdout' if folder.name.endswith('holdout') else (
            'feedback' if folder.name.endswith('training-feedback') else 'selection')
        assert evaluation['record_ids'] == [str(i) for i in plan['splits'][split]]
        assert fingerprint(evaluation['prompt']) == evaluation['prompt_sha256'] == report['prompt_sha256']
        eval_responses, eval_requests = {}, set()
        previous_sequence = 0
        for event in jsonl(folder / 'api.jsonl'):
            assert event['sequence'] > previous_sequence
            previous_sequence = event['sequence']
            if event['event'] == 'request':
                record_id = event['record_id']
                assert record_id in evaluation['record_ids']
                assert event['request'] == {'model': MODEL, 'reasoning_effort': EFFORT, 'messages': [
                    {'role': 'system', 'content': evaluation['prompt']},
                    {'role': 'user', 'content': training[int(record_id)]['text']}]}
                if split == 'holdout':
                    assert datetime.fromisoformat(event['time_utc']) >= frozen_at
                else:
                    assert datetime.fromisoformat(event['time_utc']) <= frozen_at
                eval_requests.add(record_id)
            elif event['event'] == 'response':
                assert event['response']['model'] == MODEL
                label = parse_label(event['response']['choices'][0]['message']['content'])
                assert label in (0, 1) and label == event['label']
                eval_responses[event['record_id']] = label
        assert eval_requests == set(eval_responses) == set(evaluation['record_ids'])
        truth = [training[int(i)]['label'] for i in evaluation['record_ids']]
        predicted = [eval_responses[i] for i in evaluation['record_ids']]
        assert abs(f1_score(truth, predicted, labels=[0, 1], average='macro') - report['macro_f1']) < 1e-12
        checked_evaluations += 1
    feedback_examples = {(training[i]['text'], training[i]['label']) for i in plan['splits']['feedback']}
    for request_path in (run / 'optimizer').glob('round-*/request.json'):
        optimizer_request = json.loads(request_path.read_text())
        assert optimizer_request['messages'][0]['content'] == plan['optimizer_prompt']
        assert optimizer_request['reasoning_effort'] == EFFORT and optimizer_request['model'] == MODEL
        assert set(optimizer_request) == {'model', 'messages', 'reasoning_effort'}
        settings = json.loads((request_path.parent / 'settings.json').read_text())
        assert settings['reasoning_effort'] == EFFORT and settings['timeout_seconds'] == 180
        assert datetime.fromisoformat(settings['started_at_utc']) <= frozen_at
        payload = json.loads(optimizer_request['messages'][1]['content'])
        for example in payload['training_feedback_examples']:
            assert (example['text'], example['correct_label']) in feedback_examples
    requests = set()
    request_events = 0
    failures = 0
    raw_responses = {}
    responses = {}
    previous_sequence = 0
    with (run / 'all-test/api.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            assert event['sequence'] > previous_sequence
            previous_sequence = event['sequence']
            if event['event'] == 'request':
                request_events += 1
                request = event['request']
                record_id = event['record_id']
                assert record_id in expected
                assert request['model'] == MODEL
                assert request['messages'] == [{'role': 'system', 'content': prompt},
                                               {'role': 'user', 'content': expected[record_id]}]
                assert set(request) == {'model', 'messages', 'reasoning_effort'}
                assert request['reasoning_effort'] == EFFORT
                assert datetime.fromisoformat(event['time_utc']) >= frozen_at
                requests.add(record_id)
            elif event['event'] == 'response':
                assert event['response']['model'] == MODEL
                label = parse_label(event['response']['choices'][0]['message']['content'])
                assert label in (0, 1) and label == event['label']
                responses[event['record_id']] = label
                raw_responses[event['record_id']] = {'label': label, 'response': event['response']}
            elif event['event'] in ('error', 'invalid_response'):
                failures += 1
    assert requests == set(responses) == set(expected)
    assert usage_of(raw_responses) == result['successful_response_usage']
    transport_path = run / 'all-test/transport-retries.jsonl'
    transport_retries = list(jsonl(transport_path)) if transport_path.exists() else []
    for invocation in transport_retries:
        assert invocation['reasoning_effort'] == EFFORT
        assert invocation['frozen_sha256'] == json.loads((ROOT / 'evidence/original-frozen-record.json').read_text())['original_sha256']
        assert invocation['model_generation_parameters_changed'] is False
        assert invocation['http_timeout_seconds'] == 180 and invocation['sdk_max_retries'] == 0
        assert set(invocation['record_ids']).issubset(set(expected))
        assert datetime.fromisoformat(invocation['started_at_utc']) >= frozen_at
    path = run / 'all-test/prediction.json'
    predictions = json.loads(path.read_text())
    assert [row['id'] for row in predictions] == [row['id'] for row in inputs]
    assert all(set(row) == {'id', 'label'} and type(row['label']) is int and
               row['label'] == responses[row['id']] for row in predictions)
    assert result['successful_api_records'] == 7031
    assert result['classifier_fallback_records'] == 0 and result['confidence_routing'] is False
    with zipfile.ZipFile(ROOT / 'submission/task2_24dec17_13.zip') as archive:
        assert archive.namelist() == ['prediction.json']
        assert archive.read('prediction.json') == path.read_bytes()
    assert (ROOT / 'prediction.json').read_bytes() == path.read_bytes()
    verification = {'verified': True, 'unique_test_ids': 7031, 'unique_api_response_ids': len(responses),
        'request_events': request_events, 'failed_attempts': failures, 'all_labels_match_raw_api_outputs': True,
        'all_classifier_and_optimizer_requests_xhigh': True,
        'transport_retry_invocations': len(transport_retries),
        'retry_generation_parameters_unchanged': True,
        'fallback_records': 0, 'training_groups_disjoint': True, 'prompt_frozen_before_test': True,
        'training_only_evaluations_verified': checked_evaluations, 'holdout_after_freeze': True,
        'live_credential_required': False, 'provider_disclosure_verified': True,
        'complete_organizer_materials': True, 'zip': result['submission']['zip']}
    (ROOT / 'audit-results').mkdir(exist_ok=True)
    atomic_json(ROOT / 'audit-results/verification.json', verification)
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/task2-apo')
    verify(parser.parse_args().run)

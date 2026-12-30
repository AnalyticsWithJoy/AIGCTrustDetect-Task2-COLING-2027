"""Replay the recorded final responses without API access or changing original files."""
import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
run = ROOT / 'runs/task2-apo-xhigh'
frozen = json.loads((run / 'frozen.json').read_text())
predictions = json.loads((ROOT / 'prediction.json').read_text())
expected_ids = {r['id'] for r in predictions}
assert len(predictions) == len(expected_ids) == 7031
pending, labels = set(), {}
with (run / 'all-test/api.jsonl').open() as stream:
    for line in stream:
        event = json.loads(line)
        record_id = event['record_id']
        assert record_id in expected_ids
        if event['event'] == 'request':
            request = event['request']
            assert request['model'] == frozen['model']
            assert request['reasoning_effort'] == frozen['reasoning_effort']
            assert request['messages'][0] == {'role': 'system', 'content': frozen['prompt']}
            assert len(request['messages']) == 2 and request['messages'][1]['role'] == 'user'
            pending.add(record_id)
        elif event['event'] == 'response':
            assert record_id in pending
            assert event['response']['model'] == frozen['model']
            content = event['response']['choices'][0]['message']['content'].strip()
            label = int(content) if content in ('0', '1') else json.loads(content)['label']
            assert type(label) is int and label in (0, 1) and label == event['label']
            labels[record_id] = label
assert set(labels) == expected_ids
replayed = [{'id': r['id'], 'label': labels[r['id']]} for r in predictions]
payload = json.dumps(replayed, ensure_ascii=False).encode()
assert payload == (ROOT / 'prediction.json').read_bytes()
target = ROOT / 'audit-results'
target.mkdir(exist_ok=True)
(target / 'replayed_prediction.json').write_bytes(payload)
print('Replayed 7,031 predictions byte-for-byte from logged responses; SHA-256:', hashlib.sha256(payload).hexdigest())

"""Optional new inference using the original frozen model, prompt and settings."""
import argparse, asyncio, json, os, sys
from pathlib import Path
from openai import AsyncOpenAI
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
from api_client import BASE_URL, atomic_json, read_key, sha
from api_xhigh import collect
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--workers', type=int, default=32)
p.add_argument('--key-file', type=Path, default=ROOT / '.secrets/api_key')
args = p.parse_args()
assert 1 <= args.workers <= 32
async def main():
    if not BASE_URL:
        raise ValueError('Set LLM_API_BASE_URL to an endpoint serving the recorded model')
    frozen = json.loads((ROOT / 'runs/task2-apo-xhigh/frozen.json').read_text())
    config = json.loads((ROOT / 'runs/task2-apo-xhigh/all-test/run.json').read_text())
    test = ROOT / 'data/task2/test.json'
    assert sha(test) == config['test_sha256']
    records = json.loads(test.read_text())
    output = ROOT / 'runs/fresh-inference'
    output.mkdir(parents=True, exist_ok=True)
    key = read_key(args.key_file)
    settings = {'model': frozen['model'], 'base_url': BASE_URL,
                'reasoning_effort': frozen['reasoning_effort'], 'prompt_sha256': frozen['prompt_sha256'],
                'test_sha256': config['test_sha256']}
    if (output / 'settings.json').exists():
        assert json.loads((output / 'settings.json').read_text()) == settings
    atomic_json(output / 'settings.json', settings)
    async with AsyncOpenAI(api_key=key, base_url=BASE_URL, timeout=60, max_retries=0) as client:
        responses, failures = await collect(client, records, output, key, args.workers, frozen['prompt'], allowed_labels=(0, 1))
    if len(responses) != len(records):
        if any(f.get('status_code') in (400, 401, 403, 404) for f in failures):
            raise RuntimeError('API configuration or authorization failed; inspect the redacted log')
        async with AsyncOpenAI(api_key=key, base_url=BASE_URL, timeout=180, max_retries=0) as client:
            responses, failures = await collect(client, records, output, key, min(args.workers, 4), frozen['prompt'], allowed_labels=(0, 1))
    if len(responses) != 7031:
        raise RuntimeError('Incomplete new inference; missing labels are never substituted')
    result = [{'id': r['id'], 'label': responses[r['id']]['label']} for r in records]
    (output / 'prediction.json').write_text(json.dumps(result, ensure_ascii=False))
    print('Fresh inference complete. The original submitted prediction file was not changed.')
if __name__ == '__main__':
    asyncio.run(main())

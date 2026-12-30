"""Fetch only official data and verify the preserved original hashes."""
import hashlib, json, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for item in json.loads((ROOT / 'evidence/official-data.json').read_text()):
    path = ROOT / item['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(item['url'], timeout=180) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError('Downloaded official dataset hash mismatch')
        temp = path.with_suffix('.part')
        temp.write_bytes(data)
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise ValueError('Local dataset hash mismatch')
    print(path.name, 'verified')

"""Offline package checks. Use --full after downloading and preparing official data."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--full', action='store_true')
args = p.parse_args()
manifest = json.loads((ROOT / 'package-manifest.json').read_text())
for name, item in manifest.items():
    path = ROOT / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise ValueError('Package file changed: ' + name)
print('All', len(manifest), 'package files match their recorded hashes.', flush=True)
if args.full:
    subprocess.run([sys.executable, str(ROOT / 'scripts/verify_review_logs.py')], cwd=ROOT, check=True)

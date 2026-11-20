#!/usr/bin/env python3
"""Create a sanitized, hash-listed bundle; no model weights or local secrets."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def package(destination):
    roots = ['g1', 'scripts', 'configs', 'artifacts/real-cua-smoke-two']
    files = [ROOT / name for name in ['pyproject.toml', 'uv.lock', 'budget/gcp-course-policy.json', 'budget/gcp-course-ledger.jsonl']]
    for name in roots:
        files.extend(p for p in (ROOT / name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, 'w:gz') as archive:
        for name in manifest:
            archive.add(ROOT / name, arcname=name, recursive=False)
    report = {'files': manifest, 'bundle_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(), 'bytes': destination.stat().st_size}
    destination.with_suffix('.manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('bundle_sha256', 'bytes')}))


if __name__ == '__main__':
    package(ROOT / 'artifacts/gcp-smoke-launch-20261102/g1-bundle.tar.gz')

"""Bounded two-trace smoke: modal run scripts/cloud/modal_smoke.py."""
from pathlib import Path
import modal

app = modal.App('g1-two-trace-smoke')
image = modal.Image.debian_slim(python_version='3.12').apt_install('git', 'curl').pip_install(
    'torch==2.9.1', 'torchvision==0.24.1', 'transformers==5.3.0',
    'peft==0.18.1', 'accelerate==1.12.0', 'Pillow==12.0.0',
    'safetensors==0.8.0', 'requests==2.32.5', 'pydantic==2.12.3',
    'jsonschema==4.25.1', 'fastapi==0.119.1', 'docker==7.1.0')
results = modal.Volume.from_name('g1-two-trace-results', create_if_missing=True)

@app.function(image=image, gpu='L40S', cpu=2, memory=16384, timeout=780,
              retries=0, max_containers=1, scaledown_window=2,
              volumes={'/exports': results})
def smoke(bundle: bytes):
    import subprocess, tarfile, io, hashlib, time
    from pathlib import Path
    assert hashlib.sha256(bundle).hexdigest() == 'fbdfff9c476d249fb2a7671d5463258742d1d35981dfda1cf14d3e9ba1f314fa'
    root = Path('/opt/g1'); root.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(bundle), mode='r:gz') as archive:
        archive.extractall(root, filter='data')
    out = Path('/exports') / str(int(time.time())); out.mkdir()
    try:
        code = subprocess.call(['bash', 'scripts/cloud/gcp-worker.sh'], cwd=root, timeout=660)
    finally:
        subprocess.run(['tar', '-czf', str(out/'results.tar.gz'), '-C', str(root), 'results'], check=False)
        results.commit()
    return {'exit_code': code, 'export': str(out)}

@app.local_entrypoint()
def main():
    bundle = Path('artifacts/modal-smoke/dtype-bundle.tar.gz').read_bytes()
    result = smoke.remote(bundle)
    dest = Path('artifacts/modal-smoke'); dest = dest / Path(result['export']).name; dest.mkdir(parents=True)
    import json
    (dest/'completion.json').write_text(json.dumps(result, indent=2))
    print(result)
    if result['exit_code']:
        raise SystemExit(result['exit_code'])

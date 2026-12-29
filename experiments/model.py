import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


out = Path(os.environ['KAIRO_OUTPUT_DIR'])
source = Path(os.environ['KAIRO_INPUT_SOURCES']) / 'bundled.tar'
with tarfile.open(source) as archive:
    catalog = json.load(archive.extractfile('crates/tsf/models.json'))
name, = sys.argv[1:]
model = catalog if name == catalog['name'] else catalog['models'][name]
url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}"
for entry in model['variants']['int8']['files']:
    path = entry['path']
    assert Path(path).name == path and path not in ('.', '..')
    dest = out / path
    subprocess.run(['curl', '-fsSL', '--retry', '3', '--max-time', '120', '-o', dest, f'{url}/{path}'], check=True)
    with dest.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if dest.stat().st_size != entry['size'] or digest != entry['sha256']:
        raise ValueError(f'{path}: size or SHA256 mismatch')
    print(digest, path)

import json
import os
import tarfile
from pathlib import Path

from loader import records


def record(name):
    raw, = records(name)
    return json.loads(raw)


archive = Path(os.environ['KAIRO_INPUT_SOURCES']) / 'bundled.tar'
with tarfile.open(archive) as source:
    catalog = json.load(source.extractfile('crates/tsf/models.json'))
inventory = record('firstinputs')
for item in catalog['variants']['int8']['files']:
    assert inventory['/kairo/inputs/current/' + item['path']] == item['sha256']
print('PASS first-run converter bytes match the pinned catalog')

changes = record('firstchanges')
before = record('firstreference')
after = record('firstsample')
observed = [['4-4-bundled', i, a, b] for i, (a, b) in enumerate(zip(before['commits'], after['commits'])) if a != b]
assert len(before['commits']) == len(after['commits']) == 71
assert changes == observed and len(observed) == 1
_, index, old, new = observed[0]
phrases = record('firstphrases')
end = sum(map(len, phrases[:index + 1]))
report = {'execution': 'exe_4f33b4b863fd88d019dfc4eb757d21a2', 'commit_parity': False,
          'trial': changes[0][0], 'index': index, 'input': phrases[index], 'reference': old,
          'observed': new, 'typing_ms': [ns / 1e6 for ns in after['typing_ns'][end - len(phrases[index]):end]],
          'enter_ms': after['enter_ns'][index] / 1e6}
print('MISMATCH', report)
(Path(os.environ['KAIRO_OUTPUT_DIR']) / 'mismatch.json').write_text(json.dumps(report, ensure_ascii=False))

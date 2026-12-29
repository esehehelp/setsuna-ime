import hashlib
import json
import os
from pathlib import Path

from loader import records


historical = [json.loads(row)[0] for row in records('traffic')]
rebuilt = [json.loads(row)[0] for row in records('rebuilt')]
if len(historical) != 795 or len(rebuilt) != len(historical):
    raise ValueError((len(historical), len(rebuilt)))
changes = [i for i, (old, new) in enumerate(zip(historical, rebuilt)) if old != new]
print('request differences', len(changes), changes[:10])
if changes:
    i = changes[0]
    raise AssertionError((historical[i], rebuilt[i]))
data = b''.join(json.dumps(row, sort_keys=True, ensure_ascii=False).encode() + b'\n' for row in rebuilt)
(Path(os.environ['KAIRO_OUTPUT_DIR']) / 'requests.jsonl').write_bytes(data)
print('PASS regenerated all 795 requests including order and context', hashlib.sha256(data).hexdigest())

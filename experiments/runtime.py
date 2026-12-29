import hashlib
import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from loader import records


OUT = Path(os.environ['KAIRO_OUTPUT_DIR'])
WORK = Path(os.environ['KAIRO_SCRATCH'])
MODELS = Path(os.environ['KAIRO_INPUT_MODELS'])
CURRENT = Path(os.environ['KAIRO_INPUT_CURRENT'])
TICKS = os.sysconf('SC_CLK_TCK')
REVISIONS = dict(row.split() for row in Path(__file__).with_name('revisions').read_text().splitlines())


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def install(labels):
    print('cpu:', next(line for line in Path('/proc/cpuinfo').read_text().splitlines()
                       if line.startswith('model name')), 'ticks:', TICKS)
    print('affinity:', sorted(os.sched_getaffinity(0)))
    inventory = {}
    for label in labels:
        source = Path(os.environ['KAIRO_INPUT_' + label.upper()])
        assert (source / 'revision').read_text().strip() == REVISIONS[label]
        directory = WORK / label
        directory.mkdir()
        for row in (source / 'SHA256SUMS').read_text().splitlines():
            expected, name = row.split()
            assert name in ('replay', 'setsuna-engine')
            dest = directory / name
            shutil.copyfile(source / name, dest)
            assert digest(dest) == expected
            dest.chmod(0o700)
            inventory[f'{label}/{name}'] = expected
        print('build', label, REVISIONS[label], inventory[label + '/setsuna-engine'])
    for root in (MODELS, CURRENT):
        for path in sorted(root.rglob('*')):
            if path.is_file():
                inventory[str(path)] = digest(path)
    save('inputs.json', inventory)


def model_paths():
    def manifest(root):
        path, = root.rglob('*manifest.json')
        return path
    return [manifest(CURRENT), *(manifest(MODELS / name) for name in
            ('corrector', 'reranker', 'analyzer', 'translator')),
            MODELS / 'lexicon/lexicon-v8.lexicon', MODELS / 'mixed']


def trace():
    raw, = records('flags')
    flags = json.loads(raw)
    assert flags[0] == 'daemon'
    flags = [arg.replace('/kairo/inputs/models/', f'{MODELS}/')
             .replace('/kairo/inputs/current/', f'{CURRENT}/') for arg in flags]
    events = [json.loads(line) for line in records('traffic')]
    queries = [q for q, _ in events if 'analyze' in q]
    conversions = [q for q, _ in events if 'analyze' not in q]
    assert len(queries) == 374 and len(conversions) == 421
    return flags, queries, conversions


def proc_stats(pid):
    proc = Path('/proc') / str(pid)
    fields = (proc / 'stat').read_text().rsplit(') ', 1)[1].split()
    rss = dict((line.split(':')[0], int(line.split()[1]) / 1024)
               for line in (proc / 'smaps_rollup').read_text().splitlines()
               if line.startswith(('Rss:', 'Anonymous:')))
    return {'cpu': sum(map(int, fields[11:13])) / TICKS,
            'threads': len(list((proc / 'task').iterdir())), **rss}


@contextmanager
def daemon(label, flags, tag):
    with (OUT / f'{tag}.stderr').open('wb') as log, subprocess.Popen(
        [WORK / label / 'setsuna-engine', *flags], cwd=WORK,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log
    ) as child:
        def ask(request, allow_error=False):
            child.stdin.write(json.dumps(request, ensure_ascii=False).encode() + b'\n')
            child.stdin.flush()
            response = json.loads(child.stdout.readline())
            if not allow_error and response.get('error'):
                raise RuntimeError((tag, request, response))
            return response, response.pop('engine_ms', None)

        try:
            yield child.pid, json.loads(child.stdout.readline()), ask
        finally:
            child.stdin.close()
            if child.wait(timeout=20) != 0:
                raise RuntimeError(f'{tag}: exit {child.returncode}')


def load_analyzer(ask):
    start = time.monotonic()
    while time.monotonic() - start < 30:
        response, _ = ask({'id': 0, 'analyze': ['今日は']}, allow_error=True)
        if not response.get('error'):
            return time.monotonic() - start
        if 'loading' not in response['error']:
            raise RuntimeError(response)
        time.sleep(0.005)
    raise TimeoutError('analyzer not ready')

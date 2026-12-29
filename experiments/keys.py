import itertools
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from loader import fixture
from runtime import OUT, TICKS, WORK, install, model_paths, save


def sentences():
    remaining = 1000
    result = []
    for phrase in itertools.cycle(fixture('phrases')):
        size = remaining - 1 if remaining <= len(phrase) + 2 else len(phrase)
        text = (phrase + 'ai')[:size]
        result.append(text[:-1] + 'a' if text.endswith('~') else text)
        remaining -= size + 1
        if not remaining:
            break
    assert len(result) == 71 and all(result)
    save('sentences.json', result)
    return ('\n'.join(result) + '\n').encode()


def sample(label, interval, tag, data, observe=False):
    home = WORK / tag
    home.mkdir()
    env = dict(os.environ, HOME=str(home), TMPDIR=str(home))
    for key in ('CONFIG', 'DATA', 'CACHE', 'STATE'):
        path = home / key
        path.mkdir()
        env['XDG_' + key + '_HOME'] = str(path)
    engine = WORK / label / 'setsuna-engine'
    trace = OUT / (tag + '.jsonl')
    if observe:
        env.update(REPLAY_ENGINE=str(engine), REPLAY_TRACE=str(trace))
        engine = home / 'observe.py'
        shutil.copyfile(Path(__file__).with_name('observe.py'), engine)
        engine.chmod(0o700)
    command = [WORK / label / 'replay', str(interval), engine, *model_paths()]
    before = os.getloadavg()
    start = time.monotonic()
    with (OUT / (tag + '.stderr')).open('wb') as log:
        raw = subprocess.check_output(command, input=data, cwd=home, env=env, timeout=180, stderr=log)
    row = json.loads(raw)
    row.update(elapsed=time.monotonic() - start, load_start=before, load_end=os.getloadavg())
    save(tag + '.json', row)
    assert len(row['commits']) == len(row['enter_ns']) == 71 and len(row['typing_ns']) == 929
    if observe:
        events = list(map(json.loads, trace.read_bytes().splitlines()))
        results = [(q, r) for q, r in events if 'analyze' not in q]
        explicit = [(q, r) for q, r in events if 'analyze' in q]
        assert results and all(not r.get('error') for _, r in results)
        assert all(not r.get('error') or 'loading' in r['error'] for _, r in explicit)
        metrics = dict(convert=len(results), analyze=len(explicit),
                       requested=sum(bool(q.get('analyze_first')) for q, _ in results),
                       included=sum('first_analysis' in r for _, r in results),
                       loading=sum(bool(r.get('error')) for _, r in explicit))
    else:
        front, engine = [(end[0] - begin[0]) / TICKS for begin, end in zip(row['before'], row['after'])]
        metrics = dict(cpu=front + engine, engine=engine, frontend=front,
                       rss_mib=row['after'][1][1] / 1024, ready_ms=row['ready_us'] / 1000)
        for name in ('typing', 'enter'):
            latencies = sorted(row[name + '_ns'])
            for percentile in (50, 95, 99):
                metrics[f'{name}_p{percentile}'] = latencies[len(latencies) * percentile // 100] / 1e6
    print(tag, metrics, flush=True)
    return row['commits'], metrics


def main(mode):
    trace = mode == 'traffic'
    assert mode in ('traffic', 'phases', 'repeat')
    order = ['baseline', 'bundled']
    if mode == 'phases':
        order = ['initial', 'preview', 'baseline', 'frontier', 'bundled']
    install(order)
    data = sentences()
    if not trace:
        order += order[::-1]
    if mode == 'repeat':
        order += order[2:] + order[:2]
    reports = {}
    differences = []
    reference = None
    for interval in ([35] if trace else [35, 4]):
        groups = {}
        for index, label in enumerate(order):
            tag = f'{interval}-{index}-{label}'
            commits, metrics = sample(label, interval, tag, data, observe=trace)
            if reference is None:
                reference = commits
            differences.extend((tag, i, a, b) for i, (a, b) in enumerate(zip(reference, commits)) if a != b)
            groups.setdefault(label, []).append(metrics)
        reports[interval] = groups
        for label, rows in groups.items():
            means = {key: round(statistics.mean(r[key] for r in rows), 5) for key in rows[0]}
            print('MEAN', interval, label, len(rows), json.dumps(means), flush=True)
        save('report.json', reports)
    save('differences.json', differences)
    print('OBSERVED commit differences', len(differences), differences[:5])
    if trace:
        if differences:
            raise AssertionError((len(differences), differences[:5]))
        before, after = (reports[35][label][0] for label in order)
        assert before['included'] == 0 and after['included'] > 0 and after['analyze'] < before['analyze']
        print('PASS identical 71 commits per run', mode)


if __name__ == '__main__':
    main(sys.argv[1])

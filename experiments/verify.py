import json
import os
import statistics
import tarfile
from pathlib import Path


out = Path(os.environ['KAIRO_OUTPUT_DIR'])


def read(label, filename):
    return json.loads((Path(os.environ['KAIRO_INPUT_' + label]) / filename).read_text())


def check_inputs():
    archive = Path(os.environ['KAIRO_INPUT_SOURCES']) / 'bundled.tar'
    with tarfile.open(archive) as source:
        catalog = json.load(source.extractfile('crates/tsf/models.json'))
    expected = {f['path']: f['sha256'] for f in catalog['variants']['int8']['files']}
    common = {}
    for task in ['TRAFFIC', 'PARITY', 'PHASES', 'REPEAT']:
        inventory = read(task, 'inputs.json')
        for path, digest in inventory.items():
            if common.setdefault(path, digest) != digest:
                raise ValueError(f'{task}: inconsistent input {path}')
        converter = {Path(path).name: sha for path, sha in inventory.items() if '/current/' in path}
        for name, sha in expected.items():
            if converter.get(name) != sha:
                raise ValueError(f'{task}: {name} is not the pinned converter file')
        assert sum('/models/' in path for path in inventory) == 19
    print('PASS shared inputs and all four pinned Cymbidium files', catalog['revision'])
    (out / 'inputs.json').write_text(json.dumps(common, sort_keys=True))


def compare(rows, before, after):
    result = {}
    for key in rows[before][0]:
        old = [r[key] for r in rows[before]]
        new = [r[key] for r in rows[after]]
        a, b = statistics.mean(old), statistics.mean(new)
        result[key] = dict(before=a, after=b, change_pct=100 * (b / a - 1) if a else None,
                           before_range=[min(old), max(old)], after_range=[min(new), max(new)])
    return result


def main():
    check_inputs()
    reference = read('TRAFFIC', '35-0-baseline.json')['commits']
    sentences = read('TRAFFIC', 'sentences.json')
    assert len(reference) == len(sentences) == 71
    result = {}
    differences = []
    for task, repeats in [('PHASES', 2), ('REPEAT', 4)]:
        print(task, 'internal differences', read(task, 'differences.json')[:5])
        assert read(task, 'sentences.json') == sentences
        report = read(task, 'report.json')
        for interval in ['35', '4']:
            rows = report[interval]
            assert len(rows) == (5 if task == 'PHASES' else 2)
            assert all(len(group) == repeats for group in rows.values())
            root = Path(os.environ['KAIRO_INPUT_' + task])
            trials = list(root.glob(interval + '-*-*.json'))
            assert len(trials) == len(rows) * repeats
            for path in trials:
                raw = json.loads(path.read_text())
                assert len(raw['commits']) == len(reference)
                differences.extend((task, path.name, i, a, b)
                                   for i, (a, b) in enumerate(zip(reference, raw['commits'])) if a != b)
                assert len(raw['typing_ns']) == 929 and len(raw['enter_ns']) == 71
            for label in (['initial', 'baseline'] if task == 'PHASES' else ['baseline']):
                tag = f'{task}-{interval}-{label}-bundled'
                result[tag] = metrics = compare(rows, label, 'bundled')
                print(tag, 'runs per revision', repeats)
                for metric in ('cpu', 'rss_mib', 'typing_p50', 'typing_p95', 'typing_p99', 'enter_p99'):
                    item = metrics[metric]
                    print(metric, *(round(item[k], 4) for k in ('before', 'after', 'change_pct')))
    for task, name, metric in [('PARITY', 'baseline', 'total_ms'), ('TRAFFIC', 'baseline', 'analyze')]:
        rows = read(task, 'report.json')
        if task == 'TRAFFIC':
            rows = rows['35']
        result[task] = compare(rows, name, 'bundled')
        print(task, metric, result[task][metric])
    (out / 'comparisons.json').write_text(json.dumps(result, allow_nan=False, indent=2))
    (out / 'differences.json').write_text(json.dumps(differences, ensure_ascii=False))
    if differences:
        raise AssertionError((len(differences), differences[:5]))
    print('PASS 36 timed runs, identical input and commits')


if __name__ == '__main__':
    main()

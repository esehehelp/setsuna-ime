import statistics
import time
from pathlib import Path

from loader import fixture
from runtime import MODELS, OUT, daemon, install, load_analyzer, model_paths, proc_stats, save, trace


def worker_stats(pid):
    switches = nanos = workers = 0
    for task in (Path('/proc') / str(pid) / 'task').iterdir():
        if (task / 'comm').read_text().startswith('translate-'):
            workers += 1
            switches += next(int(line.split()[1]) for line in (task / 'status').read_text().splitlines()
                             if line.startswith('voluntary_ctxt_switches:'))
            nanos += int((task / 'schedstat').read_text().split()[0])
    return workers, switches, nanos


def main():
    texts = fixture('translations')
    _, _, conversions = trace()
    _, corrector, reranker, analyzer, translator, *_ = model_paths()
    converter, = (MODELS / 'converter').glob('*manifest.json')
    flags = ['daemon', '--manifest', converter, '--analyzer', analyzer, '--corrector', corrector,
             '--reranker', reranker, '--translator', translator]
    labels = ['initial', 'preview', 'bundled']
    install(labels)
    outputs = None
    groups = {}
    for run, label in enumerate(labels + labels[::-1]):
        tag = f'{run}-{label}'
        unload = run == len(labels)
        idle = '3' if unload else '300'
        with daemon(label, flags + ['--translator-idle-secs', idle], tag) as (pid, ready, ask):
            assert ready['translator']
            load_analyzer(ask)
            for request in conversions[:32]:
                ask(request)
            time.sleep(2)
            before = proc_stats(pid)
            stderr = OUT / (tag + '.stderr')
            assert ('[engine] translator ' in stderr.read_text()) == (label == 'initial')
            times, results = [], []
            for i, text in enumerate(texts):
                start = time.monotonic()
                answer, _ = ask(dict(id=i, translate=text))
                times.append(1000 * (time.monotonic() - start))
                results.append(answer['translation'])
            if outputs is None:
                outputs = results
            assert all(results) and results == outputs and results[0] == "It's sunny today."
            row = dict(rss_mib=before['Rss'], anon_mib=before['Anonymous'], threads=before['threads'],
                       first_ms=times[0], warm_ms=statistics.median(times[1:]))
            print(tag, row, flush=True)
            groups.setdefault(label, []).append(row)
            if run < len(labels):
                time.sleep(1)
                workers, count, ns = worker_stats(pid)
                time.sleep(12)
                n, count2, ns2 = worker_stats(pid)
                assert n == workers and n > 0
                row.update(workers=n, idle_switches=count2 - count, idle_cpu_ms=(ns2 - ns) / 1e6)
                print('IDLE 12s', label, row, flush=True)
            if unload:
                for request in conversions[:21]:
                    ask(request)
                    time.sleep(1)
                    if 'translator let go' in stderr.read_text():
                        break
                assert 'translator let go' in stderr.read_text()
                assert ask(dict(id=500, translate=texts[0]))[0]['translation'] == outputs[0]
                assert sum('translator ' in line and ' loaded in ' in line
                           for line in stderr.read_text().splitlines()) == 2
                print('PASS idle release while typing and cold reload')
            save(tag + '.json', dict(times=times, results=results, metrics=row))
    for label, rows in groups.items():
        print('MEAN', label, {key: round(statistics.mean(r[key] for r in rows), 3)
                              for key in rows[0].keys() & rows[1].keys()})
    save('report.json', groups)
    print('PASS translations', len(outputs))


if __name__ == '__main__':
    main()

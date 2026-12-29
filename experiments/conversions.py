import statistics
import time

from runtime import CURRENT, daemon, install, load_analyzer, model_paths, proc_stats, save, trace


def main():
    _, _, requests = trace()
    converter, corrector, reranker, analyzer, *_ = model_paths()
    flags = ['daemon', '--manifest', converter, '--corrector', corrector, '--reranker', reranker]
    order = ['preview', 'baseline', 'bundled']
    install(order)
    print('converter', converter.relative_to(CURRENT))
    reports = {}
    for enabled in [True, False]:
        inputs = requests if enabled else requests[:88]
        args = flags + (['--analyzer', analyzer] if enabled else [])
        reference = None
        groups = {}
        for i, label in enumerate(order + order[::-1] if enabled else order):
            tag = f'{enabled}-{i}-{label}'
            with daemon(label, args, tag) as (pid, ready, ask):
                assert ready['analyzer'] == enabled
                if enabled:
                    load_analyzer(ask)
                cold = proc_stats(pid)
                start = time.monotonic()
                answers, times = zip(*(ask(req) for req in inputs))
                elapsed = time.monotonic() - start
                end = proc_stats(pid)
                assert all(answer['candidates'] for answer in answers)
                if reference is None:
                    reference = answers
                    save(f'expected-{enabled}.json', answers)
                changes = [j for j, pair in enumerate(zip(answers, reference)) if pair[0] != pair[1]]
                row = dict(cpu=end['cpu'] - cold['cpu'], elapsed=elapsed, rss_mib=end['Rss'],
                           p50=statistics.median(times), p95=sorted(times)[len(times) * 95 // 100])
                print(tag, row, 'changes', len(changes), flush=True)
                save(tag + '.json', dict(metrics=row, times=times, changes=changes))
                if changes:
                    raise AssertionError((tag, changes[:5]))
                groups.setdefault(label, []).append(row)
        for label, rows in groups.items():
            print('MEAN', enabled, label, {k: round(statistics.mean(row[k] for row in rows), 4)
                                           for k in rows[0]})
        reports[str(enabled)] = groups
    save('report.json', reports)
    print('PASS 421 with and 88 without analyzer, full conversion responses')


if __name__ == '__main__':
    main()

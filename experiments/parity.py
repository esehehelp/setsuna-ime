import random
import statistics

from runtime import daemon, install, load_analyzer, proc_stats, save, trace


def extra_queries(queries):
    contexts = [
        '', 'これは', 'あの時、', '私は、', '東京', '昨日', '今', '朝、', 'お茶。', 'A',
        'a' * 24, ' ' * 24, '1', 'A' * 79, '漢', 'スーパー', 'abcXYZ', 'グーグル',
        '鉄道の', '漢字。', '日本語で話していた。', '👨‍👩‍👦', '1,000', '途中\n続き', '（',
        'AB-CD.,', '職場へ電車で行く途中。' * 12, '月' * 257, '。', '$', '１２', 'Σ',
        'ﾊﾟ', 'ゔ', 'え\u3099', '＠！',
    ]
    examples = [
        ('今日は', 'きょうは'), ('今日は', 'こんにちは'), ('今日は', 'あしたは'),
        ('日は晴れ', 'ひははれ'), ('明日', 'あす'), ('明日', 'あした'),
        ('十分', 'じゅっぷん'), ('十分', 'じゅうぶん'), ('描いた', 'かいた'),
        ('行った', 'いった'), ('今年は晴れ', 'ことしははれ'), ('a', 'a'), ('bbb', 'bbb'),
        ('東京', 'とうきょう'), ('1月', '1がつ'), ('とても', 'とても'), ('B' * 26, 'B' * 26),
        ('!!', '!!'), ('バレ', 'はれ'), ('１，０００', '1000'), ('🧑‍💻', 'え'), ('ﾊﾟﾝ', 'ぱん'),
        ('コンピューターです。', 'こんぴゅーたーです。'), ('  ', '  '), ('どうぞ', None), ('', ''),
    ]
    items = [dict(text=t, reading=r, context=c) for c in contexts for t, r in examples]
    randomizer = random.Random(1451)
    inputs = [item for q in queries for item in q['analyze']]
    for i in range(1600):
        item = randomizer.choice(inputs).copy()
        item['context'] = randomizer.choice(contexts + list(item.get('context', '')[-9:]))
        if i % 3 == 0:
            item.pop('reading', None)
        elif i % 3 == 1:
            item['reading'] = randomizer.choice(inputs).get('reading')
        items.append(item)
    assert len(items) == 2536
    return [dict(id=i + 11, analyze=items[i:i + 16]) for i in range(0, len(items), 16)]


def main():
    flags, queries, conversions = trace()
    extra = extra_queries(queries)
    order = ['baseline', 'frontier', 'bundled']
    install(order)
    references = {}
    measurements = {}
    for run, label in enumerate(order + order[::-1]):
        tag = f'{run}-{label}'
        with daemon(label, flags, tag) as (pid, ready, ask):
            assert ready['analyzer']
            cold = proc_stats(pid)
            load = load_analyzer(ask)
            warm = proc_stats(pid)

            def check(key, request):
                result, elapsed = ask(request)
                if result != references.setdefault(key, result):
                    raise AssertionError((tag, key, request))
                return elapsed

            times = [check(('trace', i), q) for _ in range(3) for i, q in enumerate(queries)]
            after = proc_stats(pid)
            metrics = dict(rss_mib=warm['Rss'] - cold['Rss'], anon_mib=warm['Anonymous'] - cold['Anonymous'],
                           load_ms=load * 1000, cpu=(after['cpu'] - warm['cpu']) / 3,
                           total_ms=sum(times) / 3, p50=statistics.median(times),
                           p95=sorted(times)[len(times) * 95 // 100])
            measurements.setdefault(label, []).append(metrics)
            print(tag, metrics, flush=True)
            save(tag + '.json', dict(times=times, cold=cold, warm=warm, after=after, metrics=metrics))
            for i, q in enumerate(extra):
                check(('extra', i), q)
            if run >= len(order):
                continue
            words = 0
            for i, q in enumerate(conversions):
                check(('conversion', i), q)
                expected = references['conversion', i]
                assert 'first_analysis' not in expected
                if label == 'baseline':
                    item = dict(text=expected['candidates'][0], reading=q['reading'], context=q.get('context', ''))
                    answer, _ = ask(dict(id=q['id'], analyze=[item]))
                    references['explicit', i] = answer['analyses'][0]
                elif label == 'bundled':
                    response, _ = ask(dict(q, analyze_first=True))
                    actual = response.pop('first_analysis')
                    assert response == expected and actual == references['explicit', i], i
                    words += len(actual)
            if label == 'bundled':
                print('PASS bundled vs explicit', len(conversions), 'words', words)
            for i, variant in enumerate([{'continue_beam': 1}, {'context': 'あ' * 81}, {'reading': ''},
                                         {'reading': 'い' * 81}, {'analyze_first': False}]):
                check(('legacy', i), dict(conversions[2], analyze_first=True) | variant)
    with daemon('bundled', [a for a in flags if not a.startswith('--analyzer=')], 'disabled') as (_, ready, ask):
        assert not ready['analyzer']
        request = conversions[0]
        assert ask(dict(request, analyze_first=True))[0] == ask(request)[0]
    save('report.json', measurements)
    for label, rows in measurements.items():
        print('MEAN', label, {key: round(statistics.mean(r[key] for r in rows), 6) for key in rows[0]})
    print('PASS 2910 analyses, 421 conversions, legacy and disabled analyzer')


if __name__ == '__main__':
    main()

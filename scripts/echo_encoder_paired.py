#!/usr/bin/env python3
"""Effect of the heading echo on sentence-encoder segmentation, paired on identical documents.

For each language, samples documents present in both released datasets
(dataset/<lang>.with_echo*.jsonl.gz and dataset/<lang>.clean*.jsonl.gz, matched by URL),
embeds every sentence once and scores each encoder with the heading echo kept and removed
(k given, boundaries at the k-1 deepest local minima, as in the main runs).
Writes per-document P_k / WindowDiff and paired bootstrap confidence intervals to --out (JSON).
"""
from __future__ import annotations

import argparse, glob, gzip, json, os, random, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import pk_metric, windowdiff  # noqa: E402

ENCODERS = {  # name: (model, pooling, prefix) -- as in the main runs
    'congen': ('LazarusNLP/congen-indobert-base', 'mean', ''),
    'e5': ('intfloat/multilingual-e5-base', 'mean', 'query: '),
}


def load(pattern):
    docs = {}
    for f in sorted(glob.glob(pattern)):
        for line in gzip.open(f, 'rt', encoding='utf-8'):
            d = json.loads(line)
            docs[d['url']] = d
    return docs


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--langs', default='id,jv,su,min,mad,ban')
    ap.add_argument('--encoders', default='congen,e5')
    ap.add_argument('--n-docs', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    from segmentation.bert_segmenter import BertSegmenter

    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for lang in args.langs.split(','):
        E = load(f'dataset/{lang}.with_echo*.jsonl.gz')
        C = load(f'dataset/{lang}.clean*.jsonl.gz')
        common = sorted(set(E) & set(C))
        sample = random.Random(args.seed).sample(common, min(args.n_docs, len(common)))
        res = out.setdefault(lang, {'n_common': len(common), 'docs': sample, 'scores': {}})
        for setting, D in (('echo', E), ('clean', C)):
            key = f'none_{setting}'
            if key not in res['scores']:
                res['scores'][key] = [[pk_metric(D[u]['boundaries'], [], len(D[u]['sentences'])),
                                       windowdiff(D[u]['boundaries'], [], len(D[u]['sentences']))] for u in sample]
        for name in args.encoders.split(','):
            if f'{name}_clean' in res['scores']:
                continue
            model, pooling, prefix = ENCODERS[name]
            seg = BertSegmenter(model_name=model, pooling=pooling, prefix=prefix)
            cache = {}
            enc = seg.encode

            def cached_encode(sentences, batch_size=32):
                new = [s for s in dict.fromkeys(sentences) if s not in cache]
                if new:
                    for s, v in zip(new, enc(new, batch_size)):
                        cache[s] = v
                return np.vstack([cache[s] for s in sentences])
            seg.encode = cached_encode
            for setting, D in (('echo', E), ('clean', C)):
                sc = []
                for u in sample:
                    d = D[u]; n = len(d['sentences'])
                    pred = seg.segment(d['sentences'], k_segments=len(d['boundaries']) + 1)
                    sc.append([pk_metric(d['boundaries'], pred, n), windowdiff(d['boundaries'], pred, n)])
                res['scores'][f'{name}_{setting}'] = sc
            print(lang, name, {k: round(float(np.mean([s[0] for s in v])), 4) for k, v in res['scores'].items()}, flush=True)
            json.dump(out, open(args.out, 'w'))
        # summary: means and paired differences (clean minus echo) with 95% bootstrap CIs
        summ = {}
        for k, v in res['scores'].items():
            summ[k] = {'pk': float(np.mean([s[0] for s in v])), 'wd': float(np.mean([s[1] for s in v])), 'pk_ci': boot_ci([s[0] for s in v])}
        for name in ['none'] + args.encoders.split(','):
            if f'{name}_echo' in res['scores'] and f'{name}_clean' in res['scores']:
                dlt = [c[0] - e[0] for c, e in zip(res['scores'][f'{name}_clean'], res['scores'][f'{name}_echo'])]
                summ[f'{name}_delta'] = {'pk': float(np.mean(dlt)), 'ci': boot_ci(dlt)}
        res['summary'] = summ
        json.dump(out, open(args.out, 'w'))


if __name__ == '__main__':
    main()

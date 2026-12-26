#!/usr/bin/env python3
"""Paired effect of the heading echo for the CPU segmenters, on identical documents.

Uses the released datasets (dataset/<lang>.with_echo*.jsonl.gz and dataset/<lang>.clean*.jsonl.gz).
A clean document is matched to the echo-kept document whose text, with the first sentence of
every segment removed, is identical (the rule of scripts/analysis.py). Every method is run with
the number of segments given, in both settings, on the matched documents only; TopicTiling's LDA
model is trained on the first 3000 documents of each full corpus and setting.

Writes per-document P_k / WindowDiff to --out (resumable) and prints echo-removed minus
echo-kept differences with 95% bootstrap confidence intervals.

  python scripts/echo_paired_methods.py --langs jv,su,mad,ban,min,id --out echo_methods.json
"""
import argparse, glob, gzip, json, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import SegmentDoc, pk_metric, windowdiff  # noqa: E402
import main as M  # noqa: E402

METHODS = ['none', 'cvs', 'c99', 'texttiling', 'topictiling', 'bayesseg', 'bayesseg_md']
_SPACE = re.compile(r'\s+')


def norm(t):
    return _SPACE.sub('', t)


def load(lang, setting):
    docs = []
    for f in sorted(glob.glob(f'dataset/{lang}.{setting}*.jsonl.gz')):
        with gzip.open(f, 'rt', encoding='utf-8') as fh:
            docs += [json.loads(x) for x in fh]
    return docs


def to_doc(d):
    return SegmentDoc(sentences=d['sentences'], true_boundaries=d['boundaries'], token_count=0,
                      segment_length=[], segment_type=[])


def matched(lang):
    echo, clean = load(lang, 'with_echo'), load(lang, 'clean')
    idx = {}
    for i, d in enumerate(echo):
        starts = set([0] + d['boundaries'])
        idx.setdefault(norm(''.join(s for j, s in enumerate(d['sentences']) if j not in starts)), i)
    pairs = [(idx[k], j) for j, d in enumerate(clean) if (k := norm(''.join(d['sentences']))) in idx]
    return echo, clean, pairs


def bootstrap_ci(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def run(method, docs, full_docs, workers):
    if method == 'none':
        return [(pk_metric(d.true_boundaries, [], len(d.sentences)),
                 windowdiff(d.true_boundaries, [], len(d.sentences))) for d in docs]
    kw = {}
    if method == 'topictiling':
        from segmentation.lda_segmenter import LdaTopicTiling
        lda = LdaTopicTiling(num_topics=50, passes=5, seed=42)
        lda.fit((d.sentences for d in full_docs), max_docs=3000)
        kw['lda_model'] = lda
    _, res = M.evaluate_parallel(docs, method, workers, **kw)
    return [(r.pk_scores, r.windiff_scores) for r in res]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--langs', default='jv,su,mad,ban,min,id')
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    store = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for lang in a.langs.split(','):
        echo, clean, pairs = matched(lang)
        e_docs = [to_doc(echo[i]) for i, _ in pairs]
        c_docs = [to_doc(clean[j]) for _, j in pairs]
        full = {'echo': [to_doc(d) for d in echo[:3000]], 'clean': [to_doc(d) for d in clean[:3000]]}
        store.setdefault(lang, {'n': len(pairs)})
        for m in a.methods.split(','):
            for setting, docs in (('echo', e_docs), ('clean', c_docs)):
                key = f'{m}_{setting}'
                if key in store[lang]:
                    continue
                store[lang][key] = run(m, docs, full[setting], a.workers)
                json.dump(store, open(a.out + '.tmp', 'w')); os.replace(a.out + '.tmp', a.out)
                print(f'{lang} {key} done', flush=True)
            e = np.array([x[0] for x in store[lang][f'{m}_echo']])
            c = np.array([x[0] for x in store[lang][f'{m}_clean']])
            lo, hi = bootstrap_ci(c - e)
            print(f'{lang} n={len(pairs)} {m:12s} Pk {e.mean():.3f} -> {c.mean():.3f}  '
                  f'delta {c.mean() - e.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]', flush=True)


if __name__ == '__main__':
    main()

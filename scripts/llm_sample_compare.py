#!/usr/bin/env python3
"""Compare methods on the fixed LLM sample (dataset/llm_sample/<lang>.jsonl.gz) with paired bootstrap CIs.

Methods computed here: no boundaries, BayesSeg (k given), BayesSeg-MD.
Methods read from pickles (lists of SegmentResult; matched to the sample by sentence text):
  --pickles name=path_glob ...   e.g. bgem3='runs/{lang}/bert/full_bgem3_*.pkl' opus='results_opus/{lang}/opus_k0.pkl'

Prints, per language, mean Pk / WD of each method on the documents that all methods cover, and
paired 95% bootstrap CIs (5000 resamples) of the per-document difference against --ref.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from segmentation.bayes import BayesSeg, BayesSegMD  # noqa: E402
from utils import pk_metric, windowdiff  # noqa: E402


def key(sents):
    return '\n'.join(sents)


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--langs', nargs='+', default=['jv', 'su', 'min', 'mad', 'ban', 'id'])
    p.add_argument('--pickles', nargs='*', default=[])
    p.add_argument('--ref', default='opus')
    p.add_argument('--json-out', default=None)
    a = p.parse_args()
    out = {}
    for lang in a.langs:
        rows = [json.loads(l) for l in gzip.open(f'dataset/llm_sample/{lang}.jsonl.gz', 'rt', encoding='utf-8')]
        scores = {}  # method -> {doc_key: (pk, wd)}

        def add(name, r, pred):
            n, g = r['n_sentences'], r['true_boundaries']
            scores.setdefault(name, {})[r['doc_key']] = (pk_metric(g, pred, n), windowdiff(g, pred, n))

        for r in rows:
            add('none', r, [])
            add('bayesseg', r, BayesSeg().segment_k(r['sentences'], k_segments=r['k']))
            add('bayesseg_md', r, BayesSegMD().segment(r['sentences']))
        bytext = {key(r['sentences']): r for r in rows}
        for spec in a.pickles:
            name, pat = spec.split('=', 1)
            for f in sorted(glob.glob(pat.format(lang=lang))):
                for res in pickle.load(open(f, 'rb')):
                    r = bytext.get(key(res.sentences))
                    if r is not None:
                        scores.setdefault(name, {})[r['doc_key']] = (res.pk_scores, res.windiff_scores)
        common = set.intersection(*(set(v) for v in scores.values()))
        common = sorted(common)
        out[lang] = {'n': len(common)}
        print(f'\n== {lang}: {len(common)} documents covered by all methods ' +
              ' '.join(f'{m}:{len(v)}' for m, v in scores.items()))
        ref = scores.get(a.ref)
        for m, v in scores.items():
            pk = np.array([v[k][0] for k in common]); wd = np.array([v[k][1] for k in common])
            line = f'  {m:12s} Pk={pk.mean():.3f} WD={wd.mean():.3f}'
            out[lang][m] = {'pk': pk.mean(), 'wd': wd.mean()}
            if ref is not None and m != a.ref:
                rpk = np.array([ref[k][0] for k in common]); rwd = np.array([ref[k][1] for k in common])
                d1, l1, h1 = boot(rpk - pk); d2, l2, h2 = boot(rwd - wd)
                line += (f' | {a.ref}-{m}: dPk={d1:+.3f} [{l1:+.3f},{h1:+.3f}]'
                         f' dWD={d2:+.3f} [{l2:+.3f},{h2:+.3f}]')
                out[lang][m].update(dpk=[d1, l1, h1], dwd=[d2, l2, h2])
            print(line)
    if a.json_out:
        json.dump(out, open(a.json_out, 'w'), indent=1)


if __name__ == '__main__':
    main()

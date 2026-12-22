#!/usr/bin/env python3
"""Score every method with and without the number of sections (k) on the fixed LLM sample.

k given  : each method places exactly k-1 boundaries (the benchmark setting).
k-free   : each method decides the number itself with its own stopping rule:
           TextTiling (its own depth cutoff), C99 / CVS / encoders (keep boundaries whose depth or
           similarity passes mean +/- 0.5 sd), BayesSeg-MD (marginal-likelihood penalty).
           BayesSeg has no k-free mode (BayesSeg-MD is its k-free counterpart).
LLM answers are read from answer folders (scripts/llm_sample.py score) with --llm name=k_dir,auto_dir.

Writes per-document scores to --out (JSON: lang -> setting -> method -> doc_key -> [pk, wd, n_pred_bounds]).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from segmentation.traditional import c99_segment, cvs_segment, run_texttiling  # noqa: E402
from segmentation.bayes import BayesSeg, BayesSegMD  # noqa: E402
from segmentation.llm_segmenter import numbers_to_bounds  # noqa: E402
from utils import pk_metric, windowdiff  # noqa: E402

ENCODERS = {  # name: (model, pooling, prefix) -- as in the main runs
    'congen': ('LazarusNLP/congen-indobert-base', 'mean', ''),
    'nusabert': ('LazarusNLP/NusaBERT-base', 'mean', ''),
    'e5': ('intfloat/multilingual-e5-base', 'mean', 'query: '),
    'bgem3': ('BAAI/bge-m3', 'cls', ''),
    'qwen3': ('Qwen/Qwen3-Embedding-0.6B', 'last', ''),
}


def load(lang):
    return [json.loads(l) for l in gzip.open(f'dataset/llm_sample/{lang}.jsonl.gz', 'rt', encoding='utf-8')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--langs', nargs='+', default=['jv', 'su', 'min', 'mad', 'ban', 'id'])
    p.add_argument('--encoders', nargs='*', default=list(ENCODERS))
    p.add_argument('--llm', nargs='*', default=[], help='name=k_answer_dir,auto_answer_dir')
    p.add_argument('--out', default='results_opus/kfree_scores.json')
    a = p.parse_args()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}

    def put(lang, setting, method, r, pred):
        n, g = r['n_sentences'], r['true_boundaries']
        out.setdefault(lang, {}).setdefault(setting, {}).setdefault(method, {})[r['doc_key']] = [
            pk_metric(g, pred, n), windowdiff(g, pred, n), len(pred)]

    data = {l: load(l) for l in a.langs}
    for lang, rows in data.items():
        t = time.time()
        have = out.get(lang, {})
        if all(len(have.get(st, {}).get(m, {})) == len(rows) for st, ms in
               (('k', ['none', 'c99', 'cvs', 'bayesseg']), ('free', ['none', 'c99', 'cvs', 'bayesseg_md', 'texttiling']))
               for m in ms):
            rows_classical = []  # already scored
        else:
            rows_classical = rows
        for r in rows_classical:
            s, k = r['sentences'], r['k']
            put(lang, 'k', 'none', r, []); put(lang, 'free', 'none', r, [])
            for setting, kk in (('k', k), ('free', None)):
                put(lang, setting, 'c99', r, c99_segment(s, window=7, k_segments=kk))
                put(lang, setting, 'cvs', r, cvs_segment(s, window=3, k_segments=kk))
            put(lang, 'k', 'bayesseg', r, BayesSeg().segment_k(s, k_segments=k))
            put(lang, 'free', 'bayesseg_md', r, BayesSegMD().segment(s))
            try:
                put(lang, 'free', 'texttiling', r, run_texttiling(s))
            except ValueError:
                put(lang, 'free', 'texttiling', r, [])
        print(f'{lang}: classical done in {time.time()-t:.0f}s', flush=True)
        for spec in a.llm:
            name, dirs = spec.split('=', 1)
            for setting, d in zip(('k', 'free'), dirs.split(',')):
                for r in rows:
                    f = os.path.join(d, lang, r['doc_key'] + '.json')
                    if os.path.exists(f):
                        try:
                            nums = json.load(open(f, encoding='utf-8')).get('boundaries') or []
                        except Exception:
                            nums = []
                        put(lang, setting, name, r, numbers_to_bounds(nums, r['n_sentences']))
    json.dump(out, open(a.out, 'w'))

    if a.encoders:
        from segmentation.bert_segmenter import BertSegmenter
        for name in a.encoders:
            if all(len(out.get(l, {}).get('free', {}).get(name, {})) == len(rows) for l, rows in data.items()):
                continue
            model, pooling, prefix = ENCODERS[name]
            seg = BertSegmenter(model_name=model, device='cpu', pooling=pooling, prefix=prefix)
            enc, cache = seg.encode, {}

            def cached(sents, batch_size=32, _enc=enc, _c=cache):
                key = tuple(sents)
                if key not in _c:
                    _c.clear(); _c[key] = _enc(sents, batch_size)
                return _c[key]
            seg.encode = cached
            for lang, rows in data.items():
                done = out.get(lang, {}).get('free', {}).get(name, {})
                if len(done) == len(rows) and len(out[lang]['k'].get(name, {})) == len(rows):
                    continue  # already scored (resume after an interruption)
                t = time.time()
                for i, r in enumerate(rows):
                    if r['doc_key'] in done and r['doc_key'] in out[lang]['k'].get(name, {}):
                        continue
                    put(lang, 'k', name, r, seg.segment(r['sentences'], k_segments=r['k'], window=3))
                    put(lang, 'free', name, r, seg.segment(r['sentences'], k_segments=None, window=3))
                    done = out[lang]['free'][name]
                    if i % 10 == 9:
                        json.dump(out, open(a.out, 'w'))  # partial save (resumable per document)
                print(f'{lang}: {name} done in {time.time()-t:.0f}s', flush=True)
                json.dump(out, open(a.out, 'w'))
            del seg


if __name__ == '__main__':
    main()

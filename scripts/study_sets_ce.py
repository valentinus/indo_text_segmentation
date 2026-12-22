#!/usr/bin/env python3
"""Rebuild the automatic conditions of the summary study without the number of sections (k-free).

  C  BayesSeg-MD (chooses k itself; replaces BayesSeg with the true k)
  E  LLM segmentation, k-free (answers produced from the prompts written by `prompts`)

Commands
  segment-c  --articles articles_full_<lang>.json ... : recompute C with BayesSeg-MD from the clean
             corpus (dataset/<lang>.clean.jsonl.gz, matched by URL); writes <out-dir>/articles_<lang>.json
             with A, B, D unchanged, the new C, and pk_C/wd_C/k_C.
  prompts    writes one k-free prompt per article (no gold, file named by a content hash) plus a
             private map hash -> article_id.
  add-e      reads LLM answers ({"boundaries": [...]}, sentence numbers) and adds segments E with pk_E/wd_E/k_E.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from human_eval import split  # noqa: E402
from languages import get_language  # noqa: E402
from segmentation.bayes import BayesSegMD  # noqa: E402
from segmentation.llm_segmenter import SYSTEM_PROMPT, numbers_to_bounds  # noqa: E402
from llm_sample import task_text  # noqa: E402
from utils import pk_metric, windowdiff  # noqa: E402


def corpus(lang):
    by = {}
    for x in gzip.open(f'dataset/{lang}.clean.jsonl.gz', 'rt', encoding='utf-8'):
        d = json.loads(x)
        s, b = d['sentences'], d['boundaries']
        d['sentences'] = eval(s) if isinstance(s, str) else s
        d['boundaries'] = eval(b) if isinstance(b, str) else b
        by.setdefault(d['url'], d)
    return by


def hkey(sents):
    return hashlib.sha1('\n'.join(sents).encode('utf-8')).hexdigest()[:16]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['segment-c', 'prompts', 'add-e'])
    p.add_argument('--langs', nargs='+', default=['jv', 'su', 'min', 'mad', 'ban'])
    p.add_argument('--in-dir', required=True, help='folder with articles_full_<lang>.json (segment-c) or articles_<lang>.json')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--prompt-dir', default=None)
    p.add_argument('--answers', default=None)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for lang in a.langs:
        by = corpus(lang)
        if a.cmd == 'segment-c':
            arts = json.load(open(os.path.join(a.in_dir, f'articles_full_{lang}.json'), encoding='utf-8'))
        else:
            arts = json.load(open(os.path.join(a.in_dir, f'articles_{lang}.json'), encoding='utf-8'))
        hmap = {}
        for art in arts:
            d = by[art['url']]
            s, g = d['sentences'], d['boundaries']
            n = len(s)
            assert ' '.join(s) == art['segments']['A'][0], art['article_id']
            if a.cmd == 'segment-c':
                pred = BayesSegMD().segment(s)
                art['pk_C_k'], art['wd_C_k'] = art.pop('pk_C', None), art.pop('wd_C', None)
                art['segments']['C'] = split(s, list(pred))
                art.update(pk_C=pk_metric(g, pred, n), wd_C=windowdiff(g, pred, n), k_C=len(pred) + 1, k_gold=len(g) + 1)
            elif a.cmd == 'prompts':
                k = hkey(s)
                hmap[k] = art['article_id']
                os.makedirs(os.path.join(a.prompt_dir, lang), exist_ok=True)
                with open(os.path.join(a.prompt_dir, lang, k + '.txt'), 'w', encoding='utf-8') as f:
                    f.write('SYSTEM:\n' + SYSTEM_PROMPT + '\n\nUSER:\n' + task_text(get_language(lang).name, s, None) + '\n')
            else:
                f = os.path.join(a.answers, lang, hkey(s) + '.json')
                nums = json.load(open(f, encoding='utf-8')).get('boundaries') or []
                pred = numbers_to_bounds(nums, n)
                art['segments']['E'] = split(s, pred)
                art.update(pk_E=pk_metric(g, pred, n), wd_E=windowdiff(g, pred, n), k_E=len(pred) + 1,
                           E_equals_D=sorted(pred) == sorted(g))
        if a.cmd == 'prompts':
            json.dump(hmap, open(os.path.join(a.out_dir, f'prompt_map_{lang}.json'), 'w'), indent=1)
            print(lang, len(hmap), 'prompts')
        else:
            json.dump(arts, open(os.path.join(a.out_dir, f'articles_{lang}.json'), 'w', encoding='utf-8'),
                      ensure_ascii=False, indent=1)
            key = 'C' if a.cmd == 'segment-c' else 'E'
            import numpy as np
            print(lang, len(arts), f'Pk_{key}={np.mean([x["pk_" + key] for x in arts]):.3f}',
                  f'k_{key}={np.mean([x["k_" + key] for x in arts]):.1f} gold k={np.mean([len(x["segments"]["D"]) for x in arts]):.1f}')


if __name__ == '__main__':
    main()

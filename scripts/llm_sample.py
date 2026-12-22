#!/usr/bin/env python3
"""Fixed LLM evaluation sample: export it, write one prompt per document, score answers.

The sample is exactly the one main.py draws with --max-docs N --seed 42 --strip-heading-echo
(the same documents as `main.py --method llm --max-docs 100`), so every method can be
compared with the LLMs on identical documents.

  export  writes dataset/llm_sample/<lang>.jsonl.gz  (doc_key, n, k, gold boundaries, sentences)
          and prompts/llm_segmentation_k_zeroshot.txt (the prompt template, for reuse)
  prompts writes one prompt file per document (no gold) to --out, for running an LLM by hand
  score   reads answers (<out>/<lang>/<doc_key>.json with {"boundaries": [...]}) and prints
          Pk / WindowDiff against the gold boundaries; --pickle writes SegmentResults

Usage:
  python scripts/llm_sample.py export --langs jv su min mad ban id --max-docs 100
  python scripts/llm_sample.py prompts --langs jv --out llm_inputs [--mode auto]
  python scripts/llm_sample.py score --langs jv --answers llm_answers --pickle results_opus
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from languages import get_language  # noqa: E402
from segmentation.llm_segmenter import SYSTEM_PROMPT, number_sentences, numbers_to_bounds  # noqa: E402
from utils import SegmentResult, pk_metric, windowdiff  # noqa: E402

SAMPLE_DIR = os.path.join('dataset', 'llm_sample')
PROMPT_FILE = os.path.join('prompts', 'llm_segmentation_k_zeroshot.txt')
PROMPT_FILE_AUTO = os.path.join('prompts', 'llm_segmentation_auto_zeroshot.txt')


def task_text(language: str, sentences, k=None) -> str:
    """Identical to LLMSegmenter._task_text: mode='k' when k is given, mode='auto' when k is None."""
    n = len(sentences)
    if k:
        how_many = f"The document has exactly {k} sections, so return exactly {k - 1} sentence numbers."
    else:
        how_many = "Decide how many sections the document has."
    return (
        f"The following {language} document has {n} numbered sentences. "
        f"Split it into contiguous topical sections. {how_many}\n"
        f"Return the numbers of the sentences that START a new section, in ascending order "
        f"(never sentence 1), as JSON: {{\"boundaries\": [...]}}.\n\n"
        f"Document:\n{number_sentences(sentences)}"
    )


def doc_key(sentences) -> str:
    return hashlib.sha1('\n'.join(sentences).encode('utf-8')).hexdigest()[:16]


def load_sample(lang: str, max_docs: int, seed: int):
    import main as m  # same loader and filters as main.py
    files = sorted(m.list_files_walk(m.default_doc_path(lang)))
    parse_kw = dict(lang=lang, skip_headings=None, min_headings=3, min_boundaries=3,
                    min_sentences=11, strip_heading_echo=True)
    docs = m.load_docs(files, parse_kw)
    if max_docs and len(docs) > max_docs:
        docs = random.Random(seed).sample(docs, max_docs)
    return docs


def cmd_export(a):
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    for lang in a.langs:
        docs = load_sample(lang, a.max_docs, a.seed)
        path = os.path.join(SAMPLE_DIR, f'{lang}.jsonl.gz')
        with gzip.open(path, 'wt', encoding='utf-8') as f:
            for i, d in enumerate(docs):
                f.write(json.dumps({'lang': lang, 'index': i, 'doc_key': doc_key(d.sentences),
                                    'n_sentences': len(d.sentences), 'k': len(d.true_boundaries) + 1,
                                    'true_boundaries': list(d.true_boundaries),
                                    'sentences': list(d.sentences)}, ensure_ascii=False) + '\n')
        print(f'{lang}: {len(docs)} documents -> {path}')
    os.makedirs(os.path.dirname(PROMPT_FILE), exist_ok=True)
    with open(PROMPT_FILE, 'w', encoding='utf-8') as f:
        f.write('# LLM segmentation prompt: zero-shot, number of sections (k) given.\n'
                '# Same text as segmentation/llm_segmenter.py (mode="k", shots=0).\n'
                '# {language}, {n}, {k}, {k_minus_1} and {numbered_sentences} are filled per document;\n'
                '# sentences are numbered "[1] ...", "[2] ...", one per line.\n\n'
                '=== SYSTEM ===\n' + SYSTEM_PROMPT + '\n\n=== USER ===\n' +
                task_text('{language}', ['{s}'] * 2, 2)
                .replace('has 2 numbered', 'has {n} numbered')
                .replace('exactly 2 sections', 'exactly {k} sections')
                .replace('exactly 1 sentence', 'exactly {k_minus_1} sentence')
                .split('Document:\n')[0] + 'Document:\n{numbered_sentences}\n')
    print(f'prompt template -> {PROMPT_FILE}')
    with open(PROMPT_FILE_AUTO, 'w', encoding='utf-8') as f:
        f.write('# LLM segmentation prompt: zero-shot, number of sections NOT given (k-free).\n'
                '# Same text as segmentation/llm_segmenter.py (mode="auto", shots=0).\n'
                '# {language}, {n} and {numbered_sentences} are filled per document;\n'
                '# sentences are numbered "[1] ...", "[2] ...", one per line.\n\n'
                '=== SYSTEM ===\n' + SYSTEM_PROMPT + '\n\n=== USER ===\n' +
                task_text('{language}', ['{s}'] * 2, None)
                .replace('has 2 numbered', 'has {n} numbered')
                .split('Document:\n')[0] + 'Document:\n{numbered_sentences}\n')
    print(f'prompt template -> {PROMPT_FILE_AUTO}')


def read_sample(lang):
    with gzip.open(os.path.join(SAMPLE_DIR, f'{lang}.jsonl.gz'), 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f]


def cmd_prompts(a):
    for lang in a.langs:
        name = get_language(lang).name
        out = os.path.join(a.out, lang)
        os.makedirs(out, exist_ok=True)
        for r in read_sample(lang):
            with open(os.path.join(out, f"{r['doc_key']}.txt"), 'w', encoding='utf-8') as f:
                f.write('SYSTEM:\n' + SYSTEM_PROMPT + '\n\nUSER:\n' + task_text(name, r['sentences'], None if a.mode == 'auto' else r['k']) + '\n')
        print(f'{lang}: prompts -> {out}')


def cmd_score(a):
    for lang in a.langs:
        res, missing, exact = [], 0, 0
        for r in read_sample(lang):
            p = os.path.join(a.answers, lang, f"{r['doc_key']}.json")
            nums = []
            if os.path.exists(p):
                try:
                    nums = json.load(open(p, encoding='utf-8')).get('boundaries') or []
                except Exception:
                    missing += 1
            else:
                missing += 1
            n = r['n_sentences']
            pred = numbers_to_bounds(nums, n)
            exact += len(set(pred)) == r['k'] - 1
            gold = r['true_boundaries']
            res.append(SegmentResult(sentences=r['sentences'], true_boundaries=gold, pred_boundaries=pred,
                                     pk_scores=pk_metric(gold, pred, n), windiff_scores=windowdiff(gold, pred, n)))
        import numpy as np
        npred = [len(r.pred_boundaries) + 1 for r in res]; ngold = [len(r.true_boundaries) + 1 for r in res]
        import numpy as np
        print(f"{lang}: n={len(res)} missing/invalid={missing} exact_k={exact} "
              f"k_pred/k_gold={np.mean(npred):.2f}/{np.mean(ngold):.2f} "
              f"Pk={np.mean([r.pk_scores for r in res]):.4f} WD={np.mean([r.windiff_scores for r in res]):.4f}")
        if a.pickle:
            os.makedirs(os.path.join(a.pickle, lang), exist_ok=True)
            with open(os.path.join(a.pickle, lang, f'{a.tag}.pkl'), 'wb') as f:
                pickle.dump(res, f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('export', 'prompts', 'score'):
        s = sub.add_parser(name)
        s.add_argument('--langs', nargs='+', default=['jv', 'su', 'min', 'mad', 'ban', 'id'])
        if name == 'export':
            s.add_argument('--max-docs', type=int, default=100)
            s.add_argument('--seed', type=int, default=42)
        if name == 'prompts':
            s.add_argument('--out', required=True)
            s.add_argument('--mode', choices=['k', 'auto'], default='k', help='auto: k not given')
        if name == 'score':
            s.add_argument('--answers', required=True)
            s.add_argument('--pickle', default=None)
            s.add_argument('--tag', default='opus_k0')
    a = p.parse_args()
    {'export': cmd_export, 'prompts': cmd_prompts, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()

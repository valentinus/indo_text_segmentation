#!/usr/bin/env python3
"""Export the segmentation datasets as gzipped JSON Lines, one record per document.

Record fields:
  id, url, title      Wikipedia article (from the wikiextractor <doc> tag)
  lang                wiki code
  sentences           list of sentences
  boundaries          indices of the sentences that start a new segment (gold,
                      from section headings); segment i spans
                      sentences[b_i : b_{i+1}] with b_0 = 0 and b_end = len(sentences)
  n_sentences, n_segments

Two settings per language:
  <lang>.clean.jsonl.gz        heading echo removed (benchmark setting of the paper)
  <lang>.with_echo.jsonl.gz    heading repeated as the first sentence of each section
                               (setting of the conference paper; contains the leak)

Example
-------
python scripts/export_jsonl.py --langs id jv su mad ban min --out dataset
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from functools import partial
from multiprocessing import Pool, cpu_count

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from main import default_doc_path, list_files_walk  # noqa: E402
from utils import parse_headings_and_content  # noqa: E402

_DOC = re.compile(r'<doc ([^>]*)>.*?</doc>\n?', re.S)
_ATTR = re.compile(r'(\w+)="([^"]*)"')


def records(path: str, lang: str, strip_echo: bool):
    with open(path, encoding='utf-8') as f:
        text = f.read()
    out = []
    for m in _DOC.finditer(text):
        docs = parse_headings_and_content(None, lang=lang, strip_heading_echo=strip_echo, html=m.group(0))
        if not docs:
            continue
        d, attrs = docs[0], dict(_ATTR.findall(m.group(1)))
        out.append({'id': attrs.get('id'), 'url': attrs.get('url'), 'title': attrs.get('title'), 'lang': lang,
                    'sentences': d.sentences, 'boundaries': [int(b) for b in d.true_boundaries],
                    'n_sentences': len(d.sentences), 'n_segments': len(d.true_boundaries) + 1})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--langs', nargs='+', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    stats_path = os.path.join(args.out, 'stats.json')
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    for lang in args.langs:
        files = sorted(list_files_walk(default_doc_path(lang)))
        for name, strip in (('clean', True), ('with_echo', False)):
            with Pool(cpu_count()) as pool:
                recs = [r for chunk in pool.imap(partial(records, lang=lang, strip_echo=strip), files, chunksize=4)
                        for r in chunk]
            path = os.path.join(args.out, f'{lang}.{name}.jsonl.gz')
            with gzip.open(path, 'wt', encoding='utf-8') as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            n = len(recs)
            stats[f'{lang}.{name}'] = {
                'documents': n,
                'sentences': sum(r['n_sentences'] for r in recs),
                'segments': sum(r['n_segments'] for r in recs),
                'avg_sentences': round(sum(r['n_sentences'] for r in recs) / max(1, n), 1),
                'avg_segments': round(sum(r['n_segments'] for r in recs) / max(1, n), 1),
                'mb': round(os.path.getsize(path) / 1e6, 1)}
            print(f'{lang}.{name}: {stats[f"{lang}.{name}"]}')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=1)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Keep only the usable articles of a wikiextractor corpus, in the same format.

An article is kept if it yields a document with the heading echo KEPT (the
larger set); every document usable with the echo removed is a subset of it, so
both settings can be rebuilt from the output. main.py and all scripts read the
output unchanged (--doc-path data/wiki/<lang>/usable).

Example
-------
python scripts/export_usable.py --lang jv            # data/wiki/jv/text -> data/wiki/jv/usable
python scripts/export_usable.py --lang id --src text --dst data/wiki/id/usable --verify
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from functools import partial
from multiprocessing import Pool, cpu_count

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from main import list_files_walk, load_docs  # noqa: E402
from utils import parse_headings_and_content  # noqa: E402

_DOC = re.compile(r'<doc [^>]*>.*?</doc>\n?', re.S)


def usable_blocks(path: str, lang: str):
    with open(path, encoding='utf-8') as f:
        text = f.read()
    keep = [b for b in _DOC.findall(text)
            if parse_headings_and_content(None, lang=lang, html=b)]
    return path, keep


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lang', required=True)
    p.add_argument('--src', default=None, help='full extract (default: text/ for id, else data/wiki/<lang>/text)')
    p.add_argument('--dst', default=None, help='default: data/wiki/<lang>/usable')
    p.add_argument('--per-file', type=int, default=500, help='articles per output file')
    p.add_argument('--verify', action='store_true', help='check both settings parse identically')
    args = p.parse_args()

    src = args.src or ('text' if args.lang == 'id' else os.path.join('data', 'wiki', args.lang, 'text'))
    dst = args.dst or os.path.join('data', 'wiki', args.lang, 'usable')
    files = sorted(list_files_walk(src))
    with Pool(cpu_count()) as pool:
        results = dict(pool.map(partial(usable_blocks, lang=args.lang), files, chunksize=4))
    blocks = [b for f in files for b in results[f]]  # keep corpus order

    os.makedirs(dst, exist_ok=True)
    for i in range(0, len(blocks), args.per_file):
        n = i // args.per_file
        sub = os.path.join(dst, chr(65 + n // 2600 % 26) + chr(65 + n // 100 % 26))
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, f'wiki_{n % 100:02d}'), 'w', encoding='utf-8') as f:
            f.writelines(blocks[i:i + args.per_file])
    size = sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(dst) for x in fs)
    print(f'{args.lang}: kept {len(blocks)} articles in {dst} ({size / 1e6:.1f} MB)')

    if args.verify:
        for echo in (False, True):
            kw = dict(lang=args.lang, strip_heading_echo=echo)
            a = load_docs(files, kw)
            b = load_docs(sorted(list_files_walk(dst)), kw)
            same = [(x.sentences, x.true_boundaries) for x in a] == [(y.sentences, y.true_boundaries) for y in b]
            print(f'  verify (heading echo {"removed" if echo else "kept"}): {len(a)} vs {len(b)} documents, '
                  f'identical: {same}')
            if not same:
                sys.exit(1)


if __name__ == '__main__':
    main()
